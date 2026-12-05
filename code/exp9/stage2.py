"""Hierarchical router 2단(깨어 있을 때만 켜지는 3축 단계) 후보 비교.

2단 과제 (common.ROUTER["S2"]): still → lying / upright, moving → locomotion / vigorous.
주의: still branch는 데이터셋과 거의 겹칩니다 (val에서 lying의 83%가 BID 밤중 W, upright의 90%가 WESAD).
  그래서 "lying vs upright"를 잘 맞혀도 기기를 보고 맞혔을 수 있습니다. 기기 차이 없이 볼 수 있는 것은
  RealWorld 안의 lying vs sitting·standing뿐이라 이 값(rw_still_bacc)을 핵심 지표로 따로 냅니다.

후보:
  feat3      3축 feature (probe.py, *_zero 뺌) + LightGBM 300 trees      window 1개
  feat3_ctx  feat3 + 과거 맥락 feature 5개 (stage1.py와 같음)           과거 5분
  R1, R3, R3s, B1, B3, R3@art   stage2_torch.py
학습 때 흔적 augmentation (방향은 그대로: artn. R3@art만 방향도 무작위). 평가 때는 ±2 g clip만.

평가 (val, 깨어 있는 window만 = 1단이 맞았다고 가정):
  macro_f1          4-class macro F1
  still_bacc        lying vs upright (예측도 두 class 중에서), balanced accuracy
  rw_still_bacc     같은 것을 RealWorld window만으로 (같은 기기 안 비교 = shortcut 없는 값)
  moving_bacc       locomotion vs vigorous, balanced accuracy
  bid_w_lying       BID 밤중 W를 lying으로 맞힌 비율, wesad_upright: WESAD를 upright로 맞힌 비율
  e2e_f1            1단(stage1/torch/R3.npz)과 연결한 5-class(조건 B) macro F1. 1단이 sleep이면 sleep,
                    still이면 2단의 lying/upright 중, moving이면 locomotion/vigorous 중 큰 것
  swap flip         흔적 하나만 바꿨을 때 4-class 예측이 바뀐 비율 (rotation은 자세를 바꾸므로 바뀌는 게 정상)

  python stage2.py                  # 전부
  python stage2.py --quick          # Mac 동작 확인
  python stage2.py --reuse-torch    # 이미 있는 torch 결과 재사용
결과: $DERIVED_ROOT/stage2/results.csv, swap.csv, stage2.log
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import f1_score, balanced_accuracy_score
from common import DERIVED, ROUTER, router_labels
from synth import SYNTH
from probe import features
from artifacts import augment, clip, SWAPS
from stage1 import ctx_feats

OUT = DERIVED / "stage2"
CLASSES = ROUTER["S2"]["classes"]; NCLS = len(CLASSES)
RUNS = ["R1:artn", "R3:artn", "R3s:artn", "B1:artn", "B3:artn", "R3:art"]


def load(split, max_days):
    d = np.load(SYNTH / f"windows_{split}.npz")
    day = d["day"]
    n = len(day) if not max_days else int(np.searchsorted(day, max_days))
    fine = d["fine"][:n]
    w = dict(X=d["X"][:n], y=router_labels(fine, "S2").astype(np.int64), yB=router_labels(fine, "B").astype(np.int64),
             ds=d["dataset"][:n].astype(np.int64), day=day[:n].astype(np.int64), t=d["t"][:n])
    u, s, c = np.unique(w["day"], return_index=True, return_counts=True)
    w["days"] = list(zip(s, s + c))
    return w


def feats_for(w, transform, chunk_days=10):
    parts = []
    for i in range(0, len(w["days"]), chunk_days):
        s, e = w["days"][i][0], w["days"][min(i + chunk_days, len(w["days"])) - 1][1]
        F = features(transform(w["X"][s:e].astype(np.float32), slice(s, e)), mag_only=False)
        parts.append(F.drop(columns=[c for c in F.columns if c.endswith("_zero")]))   # *_zero = 양자화 흔적 그 자체
    F = pd.concat(parts, ignore_index=True)
    return pd.concat([F, ctx_feats(F, w["days"])], axis=1)


def bacc(y, p):
    return balanced_accuracy_score(y, p) if len(np.unique(y)) > 1 else np.nan


def evaluate(P, w, s1=None):
    y, m = w["y"], w["y"] >= 0
    p = P.argmax(1)
    st = np.isin(y, [0, 1]); mv = np.isin(y, [2, 3])
    ps = P[:, :2].argmax(1); pm = 2 + P[:, 2:].argmax(1)
    rw = st & (w["ds"] == 0)
    r = dict(macro_f1=f1_score(y[m], p[m], average="macro"),
             still_bacc=bacc(y[st], ps[st]), rw_still_bacc=bacc(y[rw], ps[rw]), moving_bacc=bacc(y[mv], pm[mv]),
             bid_w_lying=float((ps[st & (w["ds"] == 2)] == 0).mean()),
             wesad_upright=float((ps[st & (w["ds"] == 1)] == 1).mean()))
    for c, n in enumerate(CLASSES):
        r[f"recall_{n}"] = float((p[y == c] == c).mean())
    if s1 is not None:   # 1단과 연결: 조건 B 5-class (0 sleep, 1 lying, 2 upright, 3 locomotion, 4 vigorous)
        a = s1.argmax(1)
        pB = np.where(a == 0, 0, np.where(a == 1, 1 + ps, 1 + pm))
        mB = w["yB"] >= 0
        r["e2e_f1"] = f1_score(w["yB"][mB], pB[mB], average="macro")
        r["e2e_f1_oracle_s1"] = f1_score(w["yB"][mB], np.where(w["yB"][mB] == 0, 0,
                                         np.where(np.isin(w["yB"][mB], [1, 2]), 1 + ps[mB], 1 + pm[mB])), average="macro")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-days", type=int, default=0)
    ap.add_argument("--val-max-days", type=int, default=0)
    ap.add_argument("--cap", type=int, default=30000, help="feature 모델 학습 window 수 (class마다)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--runs", nargs="*", default=RUNS, help="torch 후보 (모델:전처리)")
    ap.add_argument("--no-torch", action="store_true")
    ap.add_argument("--reuse-torch", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.max_days, args.val_max_days, args.epochs = args.max_days or 30, args.val_max_days or 6, 1
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "stage2.log", "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(f"=== {time.strftime('%Y-%m-%d %H:%M')} {vars(args)}")

    tdir = OUT / "torch"
    if not args.no_torch and not args.reuse_torch:
        cmd = [sys.executable, str(Path(__file__).with_name("stage2_torch.py")), "--out", str(tdir), "--runs", *args.runs,
               "--max-days", str(args.max_days), "--val-max-days", str(args.val_max_days), "--epochs", str(args.epochs),
               "--seed", str(args.seed)] + (["--quick"] if args.quick else [])
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log(r.stdout.rstrip())
        if r.returncode != 0:
            raise RuntimeError(f"stage2_torch.py 실패 ({r.returncode})")

    tr, va = load("train", args.max_days), load("val", args.val_max_days)
    m = va["y"] >= 0
    log(f"train {len(tr['y'])} windows, val {len(va['y'])} (깨어 있음 {m.sum()}), val class 수 "
        + " ".join(f"{n} {(va['y'] == c).sum()}" for c, n in enumerate(CLASSES))
        + f", RealWorld still {(np.isin(va['y'], [0, 1]) & (va['ds'] == 0)).sum()}")
    s1f = DERIVED / "stage1" / "torch" / "R3.npz"
    s1 = None
    if s1f.exists():
        d = np.load(s1f)
        if len(d["y"]) == len(va["y"]): s1 = d["P_val"].astype(np.float32)
    log("1단 연결: " + (f"{s1f}" if s1 is not None else "없음 (stage1.py를 같은 --val-max-days로 먼저 실행)"))

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    hour = tr["day"] * 1000 + tr["t"] // 360
    Ftr = feats_for(tr, lambda X, sl: augment(X, rng, hour[sl], rotate=False))
    Fva = feats_for(va, lambda X, sl: clip(X))
    srng = np.random.default_rng(args.seed + 1)
    Fsw = {k: feats_for(va, lambda X, sl, f=f: clip(f(X, srng, va["day"][sl]))) for k, f in SWAPS.items()}
    log(f"feature 계산 {time.time() - t0:.0f}s")
    lab = np.flatnonzero(tr["y"] >= 0)
    idx = np.sort(np.concatenate([rng.choice(lab[tr["y"][lab] == c], min(args.cap, int((tr["y"][lab] == c).sum())), replace=False)
                                  for c in range(NCLS)]))
    wcols = [c for c in Ftr.columns if not c.startswith("ctx")]
    ccols = [c for c in Ftr.columns if c.startswith("ctx")]
    probs, swaps, info = {}, {}, {}
    for name, cols in {"feat3": wcols, "feat3_ctx": wcols + ccols}.items():
        t1 = time.time()
        clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight="balanced", verbose=-1,
                                 n_jobs=args.threads, random_state=args.seed).fit(Ftr.iloc[idx][cols], tr["y"][idx])
        probs[name] = clf.predict_proba(Fva[cols])
        swaps[name] = {k: clf.predict_proba(F[cols]) for k, F in Fsw.items()}
        g = pd.Series(clf.booster_.feature_importance("gain"), cols)
        info[name] = dict(params=int(clf.booster_.num_trees() * clf.num_leaves), macs=0, train_min=(time.time() - t1) / 60)
        log(f"{name} gain 상위: " + ", ".join(f"{k} {v:.0%}" for k, v in (g / g.sum()).nlargest(5).items()))

    if not args.no_torch:
        for run in args.runs:
            tag = run.replace(":", "_"); f = tdir / f"{tag}.npz"
            if not f.exists():
                log(f"(torch 결과 없음: {f})"); continue
            d = np.load(f)
            assert np.array_equal(d["y"], va["y"]), "torch 결과의 val이 다름 (--max-days 확인)"
            name = run.replace(":artn", "").replace(":art", "@art")
            probs[name] = d["P_val"].astype(np.float32)
            swaps[name] = {k: d[f"P_{k}"].astype(np.float32) for k in SWAPS if f"P_{k}" in d.files}
            info[name] = json.loads((tdir / f"{tag}.json").read_text())

    rows, srows = [], []
    for name, P in probs.items():
        rows.append(dict(model=name, quick=args.quick, params=info[name]["params"], macs=info[name]["macs"],
                         train_min=info[name]["train_min"], **evaluate(P, va, s1)))
        p0 = P.argmax(1)
        for k, Ps in swaps[name].items():
            ps = Ps.argmax(1)
            r = dict(model=name, swap=k, quick=args.quick, flip=float((ps[m] != p0[m]).mean()))
            for c, cn in enumerate(CLASSES):
                r[f"flip_{cn}"] = float((ps[va["y"] == c] != p0[va["y"] == c]).mean())
            srows.append(r)
    df, sw = pd.DataFrame(rows), pd.DataFrame(srows)
    df.to_csv(OUT / "results.csv", index=False); sw.to_csv(OUT / "swap.csv", index=False)
    cols = ["macro_f1", "still_bacc", "rw_still_bacc", "moving_bacc", "bid_w_lying", "wesad_upright"] + \
           [c for c in ["e2e_f1", "e2e_f1_oracle_s1"] if c in df] + ["params", "macs"]
    flip = sw.pivot_table(index="model", columns="swap", values="flip", sort=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        log("\n" + df.set_index("model")[cols].to_string() + "\n\nswap flip (깨어 있는 window)\n" + flip.to_string())
    log(f"→ {OUT}")


if __name__ == "__main__":
    main()
