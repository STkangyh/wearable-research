"""stage2_axes.py 변형을 subject 재분할로 반복 평가 (어느 축 맞추기 변형을 쓸지 고르기 위해).

stage2_axes.py는 split 하나에서 변형 순위가 서버(팀 split)와 Mac(자체 split)에서 달랐습니다. RealWorld train이 9명뿐이라
subject 구성에 따라 결과가 크게 흔들리기 때문입니다. 여기서는 train과 val의 subject를 합친 뒤 반복마다 다시 나눕니다.
test와 EESM19는 쓰지 않습니다 (팀 규칙: 선정은 test 밖에서).

반복 r마다:
  RealWorld  12명 중 3명 평가, 나머지 학습
  BID·WESAD  약 1/4 평가, 나머지 학습 (전체 학습 변형용. RealWorld만 학습하는 변형은 BID·WESAD를 학습에 안 씀)
  흔적·회전 augmentation은 window마다 한 번 뽑아 고정 (반복 사이 차이는 subject 구성에서만 나오게)
평가: 평가 subject의 still window에서 같은 기기 안 bacc, BID W → lying, WESAD → upright, cross(네 recall 평균)

  python stage2_axes_rep.py               # 20회
  python stage2_axes_rep.py --reps 5      # 빠르게
결과: $DERIVED_ROOT/stage2/axes_rep.csv (반복 × 변형), stage2_axes_rep.log
"""
import argparse, json, time
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import balanced_accuracy_score
from sklearn.tree import DecisionTreeClassifier
from synth import SYNTH
from stage2 import load, OUT
from stage2_axes import make, still_subset

VARIANTS = ["base", "canon", "canon_roll", "arm", "arm_stump", "canon2", "canon2_xroll", "arm_signed", "canon3", "arm_signed3"]
EVAL_FRAC = {0: 0.25, 1: 0.25, 2: 0.25}   # dataset id → 평가 subject 비율 (RealWorld 12명 → 3명)


def window_subjects(split, w):
    """window마다 subject 이름. 합성 하루마다 RealWorld 1명, WESAD 1명, BID 1박"""
    days = json.loads((SYNTH / f"days_{split}.json").read_text())
    rw = np.array([d["rw_subject"] for d in days]); we = np.array([d["wesad_subject"] for d in days])
    bid = np.array([d["night"].split("/")[1] for d in days])
    day = w["day"]
    return np.where(w["ds"] == 0, rw[day], np.where(w["ds"] == 1, we[day], np.where(w["ds"] == 2, bid[day], "")))


def pooled(max_days):
    """train + val의 still window만 합침"""
    parts = []
    for k, split in enumerate(["train", "val"]):
        w = load(split, max_days)
        ii, y = still_subset(w, 0, None)
        parts.append(dict(X=w["X"][ii], y=y, ds=w["ds"][ii], subj=window_subjects(split, w)[ii],
                          grp=(w["day"][ii] + 10000 * k) * 1000 + w["t"][ii] // 360))
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def recalls(p, y, ds):
    rw = ds == 0
    r = dict(rw_still_bacc=balanced_accuracy_score(y[rw], p[rw]) if len(np.unique(y[rw])) > 1 else np.nan,
             rw_lying=float((p[rw & (y == 0)] == 0).mean()), rw_upright=float((p[rw & (y == 1)] == 1).mean()),
             bid_w_lying=float((p[(ds == 2) & (y == 0)] == 0).mean()), wesad_upright=float((p[(ds == 1) & (y == 1)] == 1).mean()))
    r["cross"] = np.mean([r["rw_lying"], r["rw_upright"], r["bid_w_lying"], r["wesad_upright"]])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--max-days", type=int, default=0)
    ap.add_argument("--cap", type=int, default=30000, help="전체 학습 변형의 class별 학습 window 수")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "stage2_axes_rep.log", "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(f"=== {time.strftime('%Y-%m-%d %H:%M')} {vars(args)}")
    rng = np.random.default_rng(args.seed)
    P = pooled(args.max_days)
    subs = {d: np.unique(P["subj"][P["ds"] == d]) for d in (0, 1, 2)}
    log(f"still window {len(P['y'])}개, subject: RealWorld {len(subs[0])}, WESAD {len(subs[1])}, BID {len(subs[2])}")

    # feature는 한 번만 계산 (학습용 = augmentation 입힘, 평가용 = clip만)
    t0 = time.time()
    X = P["X"].astype(np.float32)
    feats = {}
    for v in VARIANTS:
        if v == "arm_stump":
            feats[v] = feats["arm"]; continue
        feats[v] = (make(v, X, P["ds"], True, rng, P["grp"], P["subj"]), make(v, X, P["ds"], False, rng, None, P["subj"]))
    del X
    log(f"feature 계산 {time.time() - t0:.0f}s")

    rows = []
    for r in range(args.reps):
        ev = {d: rng.choice(subs[d], max(1, round(len(subs[d]) * EVAL_FRAC[d])), replace=False) for d in subs}
        is_ev = np.zeros(len(P["y"]), bool)
        for d, s in ev.items():
            is_ev |= (P["ds"] == d) & np.isin(P["subj"], s)
        ie = np.flatnonzero(is_ev)
        for rw_only in [True, False]:
            tr = ~is_ev & ((P["ds"] == 0) if rw_only else True)
            it = np.flatnonzero(tr)
            if not rw_only:   # class별 cap
                yt = P["y"][it]
                it = np.sort(np.concatenate([rng.choice(it[yt == c], min(args.cap, int((yt == c).sum())), replace=False) for c in (0, 1)]))
            for v in VARIANTS:
                Ft, Fe = feats[v]
                if v == "arm_stump":
                    clf = DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=r).fit(Ft.iloc[it][["arm_incl"]], P["y"][it])
                    p = clf.predict(Fe.iloc[ie][["arm_incl"]])
                else:
                    clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight="balanced", verbose=-1,
                                             n_jobs=args.threads, random_state=r).fit(Ft.iloc[it], P["y"][it])
                    p = clf.predict(Fe.iloc[ie])
                rows.append(dict(rep=r, variant=v, train="RealWorld만" if rw_only else "전체",
                                 **recalls(p, P["y"][ie], P["ds"][ie])))
        d = pd.DataFrame(rows)
        log(f"rep {r + 1}/{args.reps} (평가 RealWorld {', '.join(ev[0])}) cross RealWorld만: "
            + " ".join(f"{v} {d[(d.rep == r) & (d.train == 'RealWorld만') & (d.variant == v)].cross.iloc[0]:.3f}" for v in VARIANTS))
        d.to_csv(OUT / "axes_rep.csv", index=False)

    d = pd.DataFrame(rows)
    cols = ["rw_still_bacc", "bid_w_lying", "wesad_upright", "cross"]
    for tr_name in ["RealWorld만", "전체"]:
        x = d[d.train == tr_name]
        m = x.groupby("variant", sort=False)[cols].agg(["mean", "std"])
        piv = x.pivot(index="rep", columns="variant", values="cross")
        diff = piv.sub(piv["base"], axis=0)
        best = piv.idxmax(axis=1).value_counts().reindex(VARIANTS).fillna(0).astype(int)
        summ = pd.DataFrame({"cross − base 평균": diff.mean(), "cross − base > 0 비율": (diff > 0).mean(), "1위 횟수": best})
        with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
            log(f"\n[{tr_name} 학습, {args.reps}회] 평균 / 표준편차\n" + m.to_string() + "\n\n" + summ.loc[VARIANTS].to_string())
    log(f"→ {OUT}")


if __name__ == "__main__":
    main()
