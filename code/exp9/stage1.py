"""Hierarchical router 1단(항상 켜진 단계) 후보 비교.

1단 과제: |acc| 1채널로 sleep / still / moving 3-class (common.ROUTER["S1"]).
  = Level 1 (sleep vs wake) + Wake head (still vs moving). 밤중 W는 wake → still.
  still이면 2단에서 lying/upright, moving이면 locomotion/vigorous를 3축 모델로 나눔 (아직 없음).

후보 (모두 학습 때 기기 흔적을 무작위로 입힘: artifacts.augment(rotate=False). 평가 때는 ±2 g clip만):
  feat        |acc| feature 13개 (probe.py, dmag_zero 뺌) + LightGBM 300 trees       window 1개
  feat_small  같은 feature + LightGBM 20 trees, leaf 8 (센서 내장 decision tree 크기)   window 1개
  feat_ctx    feat + 과거 맥락 feature 5개 (아래) + LightGBM 300 trees                 과거 5분
  heur        맥락 feature + 현재 mag_std로 depth 3 decision tree (규칙 몇 줄)         과거 5분
  minirocket  stage1_torch.py                                                         window 1개
  R1          stage1_torch.py, 1채널 TinyCNN                                           window 1개
  R3          stage1_torch.py, 1채널 TinyCNN + GRU                                     하루 전체 (causal)
맥락 feature (causal: 현재와 과거 window만): 과거 6·30 window(1·5분)의 mag_std 평균,
  과거 30 window mag_std 최대, 과거 6·30 window 중 정지(mag_std < 0.013 g) 비율.

평가 (val 전체, 하루 단위 순서대로): 3-class macro F1 (smoothing none / hmm), L1 sleep vs wake macro F1,
  class별 recall, 시간당 전환 수, swap test (흔적 하나만 바꿨을 때 예측이 바뀐 비율).

  python stage1.py                       # 전부. train → val
  python stage1.py --quick               # Mac 동작 확인 (train 30일, val 6일, torch 1 epoch)
  python stage1.py --no-torch            # feature 후보만
  python stage1.py --reuse-torch         # 이미 있는 torch 결과(stage1/torch/*.npz) 재사용

결과: $DERIVED_ROOT/stage1/results.csv, swap.csv, stage1.log
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier, export_text
from common import DERIVED, ROUTER, router_labels
from synth import SYNTH
from probe import features
from artifacts import augment, clip, SWAPS

OUT = DERIVED / "stage1"
CLASSES = ROUTER["S1"]["classes"]; NCLS = len(CLASSES)
DS_NAMES = ["realworld", "wesad", "bid", "eesm19"]
STILL = 0.013
TORCH_MODELS = ["minirocket", "R1", "R3"]


def load(split, max_days):
    d = np.load(SYNTH / f"windows_{split}.npz")
    day = d["day"]
    n = len(day) if not max_days else int(np.searchsorted(day, max_days))
    w = dict(X=d["X"][:n], y=router_labels(d["fine"][:n], "S1").astype(np.int64), ds=d["dataset"][:n].astype(np.int64),
             day=day[:n].astype(np.int64), t=d["t"][:n])
    u, s, c = np.unique(w["day"], return_index=True, return_counts=True)
    w["days"] = list(zip(s, s + c))
    return w


def win_feats(X):
    return features(X, mag_only=True).drop(columns=["dmag_zero"])   # dmag_zero = 양자화 흔적 그 자체


def ctx_feats(F, days):
    out = []
    for s, e in days:
        m = pd.Series(F["mag_std"].to_numpy()[s:e])
        st = (m < STILL).astype(float)
        out.append(pd.DataFrame({
            "ctx6_std_mean": m.rolling(6, 1).mean(), "ctx30_std_mean": m.rolling(30, 1).mean(),
            "ctx30_std_max": m.rolling(30, 1).max(),
            "ctx6_still": st.rolling(6, 1).mean(), "ctx30_still": st.rolling(30, 1).mean()}))
    return pd.concat(out, ignore_index=True)


def feats_for(w, transform, chunk_days=10):
    """하루 묶음씩 window feature 계산 (메모리 절약). transform(X, day_slice) → X"""
    parts = []
    for i in range(0, len(w["days"]), chunk_days):
        s, e = w["days"][i][0], w["days"][min(i + chunk_days, len(w["days"])) - 1][1]
        parts.append(win_feats(transform(w["X"][s:e].astype(np.float32), slice(s, e))))
    F = pd.concat(parts, ignore_index=True)
    return pd.concat([F, ctx_feats(F, w["days"])], axis=1)


# ---------------- 평가 ----------------
def transition_matrix(w):
    A = np.ones((NCLS, NCLS))
    for s, e in w["days"]:
        y = w["y"][s:e]; a, b = y[:-1], y[1:]; ok = (a >= 0) & (b >= 0)
        np.add.at(A, (a[ok], b[ok]), 1)
    return A / A.sum(1, keepdims=True)


def hmm(P, days, A):
    out = np.empty(len(P), np.int64)
    for s, e in days:
        a = np.full(NCLS, 1 / NCLS)
        for t in range(s, e):
            a = (a @ A) * (P[t] + 1e-6); a /= a.sum(); out[t] = a.argmax()
    return out


def mf1(y, p):
    m = y >= 0
    return f1_score(y[m], p[m], average="macro")


def evaluate(P, w, A):
    rows = []
    for sm in ["none", "hmm"]:
        p = P.argmax(1) if sm == "none" else hmm(P, w["days"], A)
        m = w["y"] >= 0
        r = dict(smoothing=sm, macro_f1=mf1(w["y"], p),
                 l1_f1=f1_score(w["y"][m] == 0, p[m] == 0, average="macro"))
        for c, n in enumerate(CLASSES):
            r[f"recall_{n}"] = float((p[w["y"] == c] == c).mean())
        for i, dn in enumerate(DS_NAMES):
            md = m & (w["ds"] == i)
            if md.any(): r[f"acc_{dn}"] = float((p[md] == w["y"][md]).mean())
        r["switches_per_h"] = sum(int((np.diff(p[s:e]) != 0).sum()) for s, e in w["days"]) / (len(p) * 10 / 3600)
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-days", type=int, default=0, help="train day 수 제한 (0 = 전부)")
    ap.add_argument("--val-max-days", type=int, default=0)
    ap.add_argument("--cap", type=int, default=30000, help="feature 모델 학습 window 수 (class마다)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--no-torch", action="store_true")
    ap.add_argument("--reuse-torch", action="store_true")
    ap.add_argument("--torch-models", nargs="*", default=TORCH_MODELS)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.max_days, args.val_max_days, args.epochs = args.max_days or 30, args.val_max_days or 6, 1
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "stage1.log", "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(f"=== {time.strftime('%Y-%m-%d %H:%M')} {vars(args)}")

    # torch 후보는 먼저 별도 프로세스로 (LightGBM과 같은 프로세스면 macOS에서 segfault)
    tdir = OUT / "torch"
    if not args.no_torch and not args.reuse_torch:
        cmd = [sys.executable, str(Path(__file__).with_name("stage1_torch.py")), "--out", str(tdir),
               "--models", *args.torch_models, "--max-days", str(args.max_days), "--val-max-days", str(args.val_max_days),
               "--epochs", str(args.epochs), "--seed", str(args.seed)] + (["--quick"] if args.quick else [])
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log(r.stdout.rstrip())
        if r.returncode != 0:
            raise RuntimeError(f"stage1_torch.py 실패 ({r.returncode})")

    tr, va = load("train", args.max_days), load("val", args.val_max_days)
    A = transition_matrix(tr)
    log(f"train {len(tr['y'])} windows ({len(tr['days'])} days), val {len(va['y'])} ({len(va['days'])} days), "
        f"val class 비율 " + " ".join(f"{n} {np.mean(va['y'] == c):.2f}" for c, n in enumerate(CLASSES)))

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    # 흔적은 1시간 묶음마다 하나로 고정 (실제 기기처럼 한동안 같은 gain·noise)
    hour = tr["day"] * 1000 + tr["t"] // 360
    Ftr = feats_for(tr, lambda X, sl: augment(X, rng, hour[sl], rotate=False))
    Fva = feats_for(va, lambda X, sl: clip(X))
    srng = np.random.default_rng(args.seed + 1)
    Fsw = {k: feats_for(va, lambda X, sl, f=f: clip(f(X, srng, va["day"][sl]))) for k, f in SWAPS.items()}
    log(f"feature 계산 {time.time() - t0:.0f}s")

    lab = np.flatnonzero(tr["y"] >= 0)
    idx = np.sort(np.concatenate([rng.choice(lab[tr["y"][lab] == c], min(args.cap, int((tr["y"][lab] == c).sum())), replace=False)
                                  for c in range(NCLS)]))
    ytr = tr["y"][idx]
    wcols = [c for c in Ftr.columns if not c.startswith("ctx")]
    ccols = [c for c in Ftr.columns if c.startswith("ctx")]
    gbm = lambda n, leaves: lgb.LGBMClassifier(n_estimators=n, num_leaves=leaves, learning_rate=0.05 if n > 50 else 0.2,
                                               class_weight="balanced", verbose=-1, n_jobs=args.threads, random_state=args.seed)
    cands = {
        "feat": (gbm(300, 31), wcols),
        "feat_small": (gbm(20, 8), wcols),
        "feat_ctx": (gbm(300, 31), wcols + ccols),
        "heur": (DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=args.seed), ["mag_std"] + ccols),
    }
    probs, swaps, info = {}, {}, {}
    for name, (clf, cols) in cands.items():
        t1 = time.time()
        clf.fit(Ftr.iloc[idx][cols], ytr)
        probs[name] = clf.predict_proba(Fva[cols])
        swaps[name] = {k: clf.predict_proba(F[cols]) for k, F in Fsw.items()}
        if name == "heur":
            info[name] = dict(params=int(clf.tree_.node_count), macs=0, ops=0)
            log("heur 규칙:\n" + export_text(clf, feature_names=cols, decimals=3))
        else:
            info[name] = dict(params=int(clf.booster_.num_trees() * clf.num_leaves), macs=0, ops=0)
        info[name]["train_min"] = (time.time() - t1) / 60
        info[name]["features"] = len(cols)

    if not args.no_torch:
        for name in args.torch_models:
            f = tdir / f"{name}.npz"
            if not f.exists():
                log(f"(torch 결과 없음: {f})"); continue
            d = np.load(f)
            assert len(d["y"]) == len(va["y"]) and np.array_equal(d["y"], va["y"]), "torch 결과의 val이 다름 (--max-days 확인)"
            probs[name] = d["P_val"].astype(np.float32)
            swaps[name] = {k: d[f"P_{k}"].astype(np.float32) for k in SWAPS if f"P_{k}" in d.files}
            info[name] = json.loads((tdir / f"{name}.json").read_text())

    rows, srows = [], []
    m = va["y"] >= 0
    for name, P in probs.items():
        for r in evaluate(P, va, A):
            rows.append(dict(model=name, quick=args.quick, **info[name], **r))
        p0 = P.argmax(1)
        for k, Ps in swaps[name].items():
            ps = Ps.argmax(1)
            r = dict(model=name, swap=k, quick=args.quick, macro_f1_swap=mf1(va["y"], ps), flip=float((ps[m] != p0[m]).mean()))
            for c, cn in enumerate(CLASSES):
                r[f"flip_{cn}"] = float((ps[va["y"] == c] != p0[va["y"] == c]).mean())
            srows.append(r)
    df, sw = pd.DataFrame(rows), pd.DataFrame(srows)
    df.to_csv(OUT / "results.csv", index=False); sw.to_csv(OUT / "swap.csv", index=False)
    show = df.pivot_table(index="model", columns="smoothing", values=["macro_f1", "l1_f1", "switches_per_h"], sort=False)
    rec = df[df.smoothing == "none"].set_index("model")[[f"recall_{n}" for n in CLASSES] + ["params", "macs", "ops"]]
    flip = sw.pivot_table(index="model", columns="swap", values="flip", sort=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        log("\n" + show.to_string() + "\n\n" + rec.to_string() + "\n\nswap flip\n" + flip.to_string())
    log(f"→ {OUT}")


if __name__ == "__main__":
    main()
