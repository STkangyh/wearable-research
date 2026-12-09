"""Expert·cost 평가 (HANDOFF 6절 단계 2·3·5, README 8절).

v1 router(최종 R3, S1: sleep / still / moving, 밤중 W → still)가 고른 branch의 expert만 실행했을 때
downstream 성능과 비용을 always-on, oracle routing과 비교합니다. router는 다시 학습하지 않고 저장된 예측을 씁니다.

expert (모두 LightGBM, 팀 still head와 같은 설정, train split만으로 학습. 하이퍼파라미터 선정 없음)
  sleep     sleep으로 route된 window의 NREM / REM. |acc| feature + 과거 5·15분 맥락 (causal).
            BID와 EESM19가 기기가 달라서 방향에 무관한 |acc|만 씀. _hr 변형은 BID HR을 더함 (BID에서만 평가)
  sleep3    비교용. W / NREM / REM을 sleep expert가 직접 판단 (조건 A처럼 sleep expert가 밤 내내 켜져 W도 맡는 경우)
  posture   still → lying / upright. 12-06의 still_canon3.joblib 그대로 (README 7-1)
  activity  moving → walking / running / climbingup / climbingdown / jumping. RealWorld 3축 feature
  stress    still → stress / non-stress (baseline, amusement, meditation). WESAD EDA·TEMP·BVP + |acc|. 이때만 PPG·EDA를 켬

downstream 과제 (window 단위, 정답 label이 있는 window만)
  night     BID·EESM19 밤: W / NREM / REM. route가 sleep이 아니면 W로 봄 (밤중 W는 still이 맡음)
            test_eesm19는 night만 (낮 부분은 test와 같은 subject)
  activity  RealWorld 낮: lying / upright / walking / running / climbingup / climbingdown / jumping
  stress    WESAD 낮: stress vs non-stress (transient 제외). still로 route되지 않으면 측정 안 함 = non-stress

전략
  always-on  모든 expert가 매 window 실행 (정확도는 oracle과 같고 비용이 최대)
  oracle     정답 context로 route
  R3         v1 router 예측으로 route

  python expert_eval.py                      # val, test, test_eesm19 (window 파일이 있는 split만)
  python expert_eval.py --splits val         # val만 (설계 확인용)
macro F1 옆 95% CI는 subject bootstrap 2000회, d_ref는 같은 resample에서 (ref 전략 − 이 전략).
입력: $DERIVED_ROOT/synth/windows_*.npz, days_*.json, unified/ (HR, EDA, BVP, TEMP),
      $FOLLOWUP_ROOT/results/ (R3 예측), $FOLLOWUP_ROOT/models/still_canon3.joblib
결과: $DERIVED_ROOT/experts/ (models/, results.csv, cost.csv, expert_eval.log)
"""
import argparse
import json
import os
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

from artifacts import clip
from common import DERIVED, UNIFIED, load_rec, router_labels
from probe import features
from router import build, count_macs
from stage2_axes import full_feats, make
from synth import SYNTH, load_days

REPO = Path(__file__).resolve().parents[2]
FOLLOWUP = Path(os.environ.get("FOLLOWUP_ROOT", REPO / "_derived" / "router_followup_drive" / "10_router_followup"))
OUT = DERIVED / "experts"
W = 320
DS_NAME = {0: "realworld", 1: "wesad", 2: "bid", 3: "eesm19"}
ACT = ["lying", "upright", "walking", "running", "climbingup", "climbingdown", "jumping"]
ACT_FINE = {13: 0, 15: 1, 16: 1, 17: 2, 14: 3, 11: 4, 10: 5, 12: 6}
NIGHT = ["W", "NREM", "REM"]
SLEEP, STILL, MOVING = 0, 1, 2
LGB = dict(n_estimators=300, learning_rate=0.05, class_weight="balanced", verbose=-1, random_state=0)
ROUTER_PRED = {"val": ("10_final_R3_validation.npz", "P_val"), "test": ("10_R3_test_predictions.npz", "prediction"),
               "test_eesm19": ("10_R3_test_eesm19_predictions.npz", "prediction")}


# ---------------- window → 원본 위치 ----------------
def sources(split):
    """window마다 (dataset, subject, rec, 원본 recording 안의 가운데 sample 번호)"""
    rows = []
    for i, d in enumerate(load_days(split)):
        n = (d["n"] - W) // W + 1
        c = np.arange(n) * W + W // 2
        b = d["blocks"]
        off = np.array([x["offset"] for x in b])
        bi = np.searchsorted(off, c, side="right") - 1
        rows.append(pd.DataFrame({
            "day": i, "dataset": [b[k]["dataset"] for k in bi], "subject": [b[k]["subject"] for k in bi],
            "rec": [b[k]["rec"] for k in bi], "src": np.array([b[k]["src_start"] for k in bi]) + c - off[bi]}))
    return pd.concat(rows, ignore_index=True)


def _win_mean(cs, cs2, a, b):
    """누적합으로 [a, b) 구간 평균·표준편차. 비면 NaN"""
    n = (b - a).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = (cs[b] - cs[a]) / n
        sd = np.sqrt(np.maximum((cs2[b] - cs2[a]) / n - m ** 2, 0))
    m[n <= 0] = np.nan; sd[n <= 0] = np.nan
    return m, sd


def _fixed_rate(x, rate, sec, lo, hi):
    """고정 sampling rate 신호에서 [sec+lo, sec+hi) 평균·표준편차"""
    x = np.asarray(x, np.float64).ravel()
    cs, cs2 = np.r_[0, np.cumsum(x)], np.r_[0, np.cumsum(x ** 2)]
    a = np.clip(np.round((sec + lo) * rate).astype(int), 0, len(x))
    b = np.clip(np.round((sec + hi) * rate).astype(int), 0, len(x))
    return _win_mean(cs, cs2, a, b)


def hr_feats(src):
    """BID window의 HR feature (x_hr: acc 첫 sample 기준 초, bpm). 과거만 씀"""
    out = pd.DataFrame(index=src.index, columns=["hr_w", "hr_5", "hr_5sd", "hr_rel"], dtype=float)
    for (s, r), g in src[src.dataset == "bid"].groupby(["subject", "rec"]):
        hr = load_rec(UNIFIED / "bid" / f"{s}__{r}.npz", extras=True)["hr"]
        t, v = hr[:, 0].astype(np.float64), hr[:, 1].astype(np.float64)
        o = np.argsort(t); t, v = t[o], v[o]
        cs, cs2 = np.r_[0, np.cumsum(v)], np.r_[0, np.cumsum(v ** 2)]
        sec = g.src.to_numpy() / 32
        idx = lambda lo: np.searchsorted(t, sec + lo)
        hw, _ = _win_mean(cs, cs2, idx(-5), idx(5))
        h5, s5 = _win_mean(cs, cs2, idx(-300), idx(5))
        h30, _ = _win_mean(cs, cs2, idx(-1800), idx(5))
        out.loc[g.index] = np.c_[hw, h5, s5, h5 - h30]
    return out


def wesad_feats(src):
    """WESAD window의 EDA·TEMP·BVP feature. 과거만 씀"""
    cols = ["eda_w", "eda_wsd", "eda_60", "eda_slope", "temp_60", "temp_slope", "bvp_wsd", "bvp_hr"]
    out = pd.DataFrame(index=src.index, columns=cols, dtype=float)
    f = np.fft.rfftfreq(30 * 64, 1 / 64); band = (f >= 0.7) & (f <= 3.0)
    for s, g in src[src.dataset == "wesad"].groupby("subject"):
        r = load_rec(UNIFIED / "wesad" / f"{s}__session.npz", extras=True)
        sec = g.src.to_numpy() / 32
        ew, esd = _fixed_rate(r["eda"], 4, sec, -5, 5)
        e60, _ = _fixed_rate(r["eda"], 4, sec, -60, 0)
        ea, _ = _fixed_rate(r["eda"], 4, sec, -60, -30); eb, _ = _fixed_rate(r["eda"], 4, sec, -30, 0)
        t60, _ = _fixed_rate(r["temp"], 4, sec, -60, 0)
        ta, _ = _fixed_rate(r["temp"], 4, sec, -60, -30); tb, _ = _fixed_rate(r["temp"], 4, sec, -30, 0)
        _, bsd = _fixed_rate(r["bvp"], 64, sec, -5, 5)
        bvp = np.asarray(r["bvp"], np.float32).ravel()
        st = np.clip(np.round((sec - 30) * 64).astype(int), 0, max(len(bvp) - 1920, 0))
        hr = np.empty(len(sec))
        for k in range(0, len(sec), 4000):
            seg = bvp[st[k:k + 4000, None] + np.arange(1920)[None]]
            P = np.abs(np.fft.rfft(seg - seg.mean(1, keepdims=True), axis=1)) ** 2
            hr[k:k + 4000] = f[band][P[:, band].argmax(1)] * 60
        out.loc[g.index] = np.c_[ew, esd, e60, eb - ea, t60, tb - ta, bsd, hr]
    return out


# ---------------- IMU feature ----------------
def imu_feats(X):
    F = []
    for k in range(0, len(X), 20000):
        F.append(features(clip(X[k:k + 20000].astype(np.float32)), mag_only=True))
    return pd.concat(F, ignore_index=True).drop(columns=["dmag_zero"])


def ctx_feats(F, day):
    """하루 안에서 과거 5분(30 window)·15분(90 window) 평균. 현재 window 포함, 미래 미사용"""
    g = F[["mag_std", "dmag_mean", "log_power"]].groupby(day.values if hasattr(day, "values") else day)
    out = {}
    for K in (30, 90):
        r = g.rolling(K, min_periods=1).mean().reset_index(level=0, drop=True).sort_index()
        for c in r.columns:
            out[f"{c}_m{K}"] = r[c].to_numpy()
    out["mag_std_max30"] = g["mag_std"].rolling(30, min_periods=1).max().reset_index(level=0, drop=True).sort_index().to_numpy()
    return pd.DataFrame(out, index=F.index)


class Split:
    """split 하나의 window, label, feature (필요할 때 계산)"""
    def __init__(self, split):
        d = np.load(SYNTH / f"windows_{split}.npz")
        self.name, self.X, self.fine = split, d["X"], d["fine"].astype(int)
        self.ds, self.day = d["dataset"].astype(int), d["day"].astype(int)
        self.y = router_labels(self.fine, "S1").astype(int)
        self.src = sources(split)
        assert len(self.src) == len(self.ds) and (self.src.dataset.map({v: k for k, v in DS_NAME.items()}).to_numpy() == self.ds).all()
        self._imu = None

    @property
    def imu(self):
        if self._imu is None:
            F = imu_feats(self.X)
            self._imu = pd.concat([F, ctx_feats(F, pd.Series(self.day))], axis=1)
        return self._imu

    def labels(self):
        f, ds = self.fine, self.ds
        night = np.where((ds >= 2) & (f >= 0) & (f <= 4), np.select([f == 0, f == 4], [0, 2], 1), -1)
        act = np.where(ds == 0, pd.Series(f).map(ACT_FINE).fillna(-1).to_numpy(int), -1)
        stress = np.where((ds == 1) & np.isin(f, [20, 21, 22, 23]), (f == 21).astype(int), -1)
        return night, act, stress


def fit(X, y):
    return lgb.LGBMClassifier(n_jobs=8, **LGB).fit(X, y)


def train_experts(log):
    t0 = time.time()
    tr = Split("train")
    night, act, stress = tr.labels()
    F = tr.imu
    hr = hr_feats(tr.src)
    we = wesad_feats(tr.src)
    m = {}
    bid = (tr.ds == 2) & (night >= 0)
    sl = bid & (night > 0)
    m["sleep"] = fit(F[sl], night[sl] - 1)                         # 0 NREM, 1 REM
    m["sleep_hr"] = fit(pd.concat([F, hr], axis=1)[sl], night[sl] - 1)
    m["sleep3"] = fit(F[bid], night[bid])                          # 0 W, 1 NREM, 2 REM
    m["sleep3_hr"] = fit(pd.concat([F, hr], axis=1)[bid], night[bid])
    mv = act >= 2
    m["activity"] = fit(full_feats(clip(tr.X[mv].astype(np.float32))), act[mv] - 2)
    st = stress >= 0
    m["stress"] = fit(pd.concat([F, we], axis=1)[st], stress[st])
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    for k, v in m.items():
        joblib.dump(v, OUT / "models" / f"{k}.joblib")
    log(f"train: sleep {sl.sum()} / sleep3 {bid.sum()} / activity {mv.sum()} / stress {st.sum()} window, {time.time() - t0:.0f}s")
    return m


ROUTER_OVERRIDE = {}   # split → npz 경로 (key "P"). --router로 v1 대신 후보 router 예측을 씀


def router_pred(split, n):
    if split in ROUTER_OVERRIDE:
        r = np.load(ROUTER_OVERRIDE[split])["P"]
    else:
        f, key = ROUTER_PRED[split]
        r = np.load(FOLLOWUP / "results" / f)[key]
    r = r.argmax(1) if r.ndim == 2 else r
    assert len(r) == n
    return r.astype(int)


def subj_cm(y, p, subj, K):
    """subject별 confusion matrix (S, K, K+1). 마지막 열 = label 밖 예측 (route 안 됨 등)"""
    u, si = np.unique(subj, return_inverse=True)
    cm = np.zeros((len(u), K, K + 1))
    np.add.at(cm, (si, y, np.where((p >= 0) & (p < K), p, K)), 1)
    return cm


def macro_f1_cm(cm):
    K = cm.shape[-2]
    tp = cm[..., np.arange(K), np.arange(K)]
    d = cm[..., :, :K].sum(-2) + cm.sum(-1)   # 2tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0).mean(-1)


def score(split, task, y, cands, subj, K, refs, extra, rng, n_boot=2000):
    """macro F1 + subject bootstrap 95% CI, ref 전략과의 차이(ref − 이 전략)도 같은 resample로"""
    cms = {k: subj_cm(y, p, subj, K) for k, p in cands.items()}
    S = len(next(iter(cms.values())))
    Wb = np.stack([np.bincount(rng.integers(0, S, S), minlength=S) for _ in range(n_boot)]).astype(float)
    boot = {k: macro_f1_cm(np.einsum("bs,skl->bkl", Wb, c)) for k, c in cms.items()}
    rows = []
    for k, p in cands.items():
        r = dict(split=split, task=task, strategy=k, n=len(y), subjects=S, macro_f1=float(macro_f1_cm(cms[k].sum(0))),
                 f1_lo=np.percentile(boot[k], 2.5), f1_hi=np.percentile(boot[k], 97.5))
        if k in refs:
            d = boot[refs[k]] - boot[k]
            r.update(ref=refs[k], d_ref=float(macro_f1_cm(cms[refs[k]].sum(0)) - r["macro_f1"]),
                     d_lo=np.percentile(d, 2.5), d_hi=np.percentile(d, 97.5))
        r.update(extra(p))
        rows.append(r)
    return rows


def evaluate(split, m, still, macs, log):
    s = Split(split)
    night, act, stress = s.labels()
    routes = {"oracle": s.y, "R3": router_pred(split, len(s.y))}
    rows, cost = [], []
    rng = np.random.default_rng(0)
    subj = s.src.subject.to_numpy()
    F = s.imu
    nt = night >= 0
    if nt.any():
        hr = hr_feats(s.src)
        P2 = m["sleep"].predict(F[nt]); P3 = m["sleep3"].predict(F[nt])
        Fh = pd.concat([F, hr], axis=1)[nt]
        P2h = m["sleep_hr"].predict(Fh); P3h = m["sleep3_hr"].predict(Fh)
        yt, dsn = night[nt], s.ds[nt]
        for dsid in (2, 3):
            k = dsn == dsid
            if not k.any():
                continue
            hrs = [""] if dsid == 3 else ["", " +HR"]
            cands, refs = {}, {}
            for h in hrs:
                p2 = P2h if h else P2
                for rname, r in routes.items():
                    cands[f"{rname} → sleep expert{h}"] = np.where(r[nt] == SLEEP, p2 + 1, 0)[k]
                cands[f"sleep3{h} (W까지 sleep expert)"] = (P3h if h else P3)[k]
                refs[f"R3 → sleep expert{h}"] = f"oracle → sleep expert{h}"
                refs[f"sleep3{h} (W까지 sleep expert)"] = f"R3 → sleep expert{h}"
            a = yt[k]
            rows += score(split, f"night_{DS_NAME[dsid]}", a, cands, subj[nt][k], 3, refs,
                          lambda b: dict(kappa=cohen_kappa_score(a, b), W_recall=float((b[a == 0] == 0).mean()),
                                         REM_f1=f1_score(a == 2, b == 2, zero_division=0)), rng)
    day_part = split != "test_eesm19"   # test_eesm19의 낮 부분은 test와 같은 RealWorld·WESAD subject라 다시 세지 않음
    ak = act >= 0
    if day_part and ak.any():
        Pa = m["activity"].predict(full_feats(clip(s.X[ak].astype(np.float32)))) + 2
        Fs = make("canon3", s.X[ak].astype(np.float32), s.ds[ak], False, np.random.default_rng(0), None, None)
        Pp = still.predict(Fs[still.feature_name_])
        a = act[ak]
        cands = {f"{rn} → posture·activity expert": np.select([r[ak] == MOVING, r[ak] == STILL], [Pa, Pp], -1)
                 for rn, r in routes.items()}
        rows += score(split, "activity_realworld", a, cands, subj[ak], 7,
                      {"R3 → posture·activity expert": "oracle → posture·activity expert"},
                      lambda b: dict(accuracy=float((b == a).mean())), rng)
    sk = stress >= 0
    if day_part and sk.any():
        we = wesad_feats(s.src)
        Ps = m["stress"].predict(pd.concat([F, we], axis=1)[sk])
        a = stress[sk]
        cands = {f"{rn} → stress expert": np.where(r[sk] == STILL, Ps, 0) for rn, r in routes.items()}
        cov = {k: float((r[sk] == STILL).mean()) for k, r in zip(cands, routes.values())}
        rows += score(split, "stress_wesad", a, cands, subj[sk], 2, {"R3 → stress expert": "oracle → stress expert"},
                      lambda b: dict(stress_f1=f1_score(a, b), bacc=balanced_accuracy_score(a, b)), rng)
        for r in rows[-2:]:
            r["coverage"] = cov[r["strategy"]]
    # 비용: 전체 window 기준 (label 없는 window 포함)
    trees = {k: v.booster_.num_trees() for k, v in m.items()}
    trees["posture"] = still.booster_.num_trees()
    is_night = s.ds >= 2
    for rname, r in {"always-on": None, **routes}.items():
        calls = {e: 1.0 for e in ["sleep", "posture", "stress", "activity"]} if r is None else {
            "sleep": float((r == SLEEP).mean()), "posture": float((r == STILL).mean()),
            "stress": float((r == STILL).mean()), "activity": float((r == MOVING).mean())}
        night_ppg = 1.0 if r is None else float((r[is_night] == STILL).mean())
        tree_evals = sum(calls[e] * trees["sleep" if e == "sleep" else e] for e in calls)
        cost.append(dict(split=split, strategy=rname, hours=len(s.y) * 10 / 3600, **{f"call_{k}": v for k, v in calls.items()},
                         hr_on=calls["sleep"], ppg_eda_on=calls["stress"], ppg_eda_on_night=night_ppg,
                         router_macs=0 if rname == "oracle" else (0 if r is None else macs), tree_evals=tree_evals))
    log(f"{split}: {len(s.y)} window 평가 끝")
    return rows, cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=["val", "test", "test_eesm19"])
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--router", nargs="*", default=[], help="split=경로.npz (후보 router 예측, key P)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ROUTER_OVERRIDE.update(x.split("=", 1) for x in a.router)
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "expert_eval.log", "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    torch.set_num_threads(1)
    macs = count_macs(build("R3", 1, 3), 1)   # LightGBM보다 먼저: macOS에서 torch와 LightGBM의 OpenMP가 섞이면 멈춤
    log(f"R3 router: window당 {macs / 1e6:.2f}M MACs")
    names = ["sleep", "sleep_hr", "sleep3", "sleep3_hr", "activity", "stress"]
    if a.retrain or not all((OUT / "models" / f"{k}.joblib").exists() for k in names):
        m = train_experts(log)
    else:
        m = {k: joblib.load(OUT / "models" / f"{k}.joblib") for k in names}
    still = joblib.load(FOLLOWUP / "models" / "still_canon3.joblib")
    rows, cost = [], []
    for split in a.splits:
        if not (SYNTH / f"windows_{split}.npz").exists():
            log(f"{split}: window 파일 없음, 건너뜀"); continue
        r, c = evaluate(split, m, still, macs, log)
        rows += r; cost += c
    R, C = pd.DataFrame(rows), pd.DataFrame(cost)
    tag = "_".join(a.splits) + (f"_{a.tag}" if a.tag else "")
    R.to_csv(OUT / f"results_{tag}.csv", index=False); C.to_csv(OUT / f"cost_{tag}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        log(R.to_string(index=False)); log(C.to_string(index=False))


if __name__ == "__main__":
    main()
