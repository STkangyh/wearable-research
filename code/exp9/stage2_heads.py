"""2단을 branch별 head로 따로 학습 (stage2.py는 4-class 하나로 학습).

stage2.py 결과에서 나온 두 가지를 반영합니다.
  1. 방향 정보의 역할이 branch마다 반대: 방향을 무작위로 돌리면 still은 우연 수준, moving은 가장 좋아짐
     → still head는 방향을 보존(artn), moving head는 방향 무작위(art) 또는 |acc|만
  2. still branch는 데이터셋과 겹침 (lying ≈ BID 밤중 W, upright ≈ WESAD)
     → still head를 RealWorld window만으로 학습한 버전(_rw)도 비교 (같은 기기 안에서만 자세를 배우게)

still head (lying vs upright, still window만 학습):
  still_feat[_rw]   3축 feature (probe.py, *_zero 뺌) + LightGBM 300
  still_grav[_rw]   중력 방향만: window 평균 벡터의 단위 벡터(gx, gy, gz), 크기, |acc| std + LightGBM 100
  R1/R3:artn:still[:rw]   stage2_torch.py
moving head (locomotion vs vigorous, moving window만 학습. moving은 거의 전부 RealWorld):
  moving_mag        |acc| feature (방향 무관) + LightGBM 300
  moving_feat       3축 feature + LightGBM 300
  R1:artn·R1:art·R3:art:moving   stage2_torch.py

평가 (val): still head는 still window에서, moving head는 moving window에서 (1단이 맞았다고 가정).
  rw_still_bacc가 기기 차이 없는 핵심 지표. 마지막에 1단 R3 + still head + moving head를 연결한 5-class F1(e2e)을
  stage2.py의 4-class 하나짜리(R3, feat3_ctx)와 비교합니다.

  python stage2_heads.py            # 전부
  python stage2_heads.py --quick
  python stage2_heads.py --reuse-torch
결과: $DERIVED_ROOT/stage2/heads.csv, heads_swap.csv, heads_e2e.csv, stage2_heads.log
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import f1_score, balanced_accuracy_score
from common import DERIVED
from probe import features
from artifacts import augment, clip, SWAPS
from stage2 import load, OUT

STILL_RUNS = ["R1:artn:still", "R1:artn:still:rw", "R3:artn:still", "R3:artn:still:rw"]
MOVING_RUNS = ["R1:artn:moving", "R1:art:moving", "R3:art:moving"]
HEADS = {"still": [0, 1], "moving": [2, 3]}


def head_y(y, head):
    out = np.full_like(y, -1)
    for k, c in enumerate(HEADS[head]):
        out[y == c] = k
    return out


def grav_feats(X):
    g = X.mean(1)
    n = np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
    m = np.linalg.norm(X, axis=2)
    return pd.DataFrame({"gx": g[:, 0] / n[:, 0], "gy": g[:, 1] / n[:, 0], "gz": g[:, 2] / n[:, 0],
                         "g_norm": n[:, 0], "mag_std": m.std(1)})


def all_feats(X):
    F = features(X, mag_only=False)
    F = F.drop(columns=[c for c in F.columns if c.endswith("_zero")])
    return pd.concat([F, grav_feats(X).drop(columns=["mag_std"])], axis=1)


def feats_for(w, transform, chunk_days=10):
    parts = []
    for i in range(0, len(w["days"]), chunk_days):
        s, e = w["days"][i][0], w["days"][min(i + chunk_days, len(w["days"])) - 1][1]
        parts.append(all_feats(transform(w["X"][s:e].astype(np.float32), slice(s, e))))
    return pd.concat(parts, ignore_index=True)


def bacc(y, p):
    return balanced_accuracy_score(y, p) if len(np.unique(y)) > 1 else np.nan


def eval_still(P, w):
    y = head_y(w["y"], "still"); m = y >= 0; p = P.argmax(1)
    rw = m & (w["ds"] == 0)
    return dict(still_bacc=bacc(y[m], p[m]), rw_still_bacc=bacc(y[rw], p[rw]),
                rw_lying=float((p[rw & (y == 0)] == 0).mean()), rw_upright=float((p[rw & (y == 1)] == 1).mean()),
                bid_w_lying=float((p[m & (w["ds"] == 2)] == 0).mean()),
                wesad_upright=float((p[m & (w["ds"] == 1)] == 1).mean()))


def eval_moving(P, w):
    y = head_y(w["y"], "moving"); m = y >= 0; p = P.argmax(1)
    return dict(moving_bacc=bacc(y[m], p[m]), recall_locomotion=float((p[y == 0] == 0).mean()),
                recall_vigorous=float((p[y == 1] == 1).mean()))


def e2e(s1, Pst, Pmv, w):
    """1단 argmax → sleep / still head / moving head. 조건 B 5-class macro F1"""
    a = s1.argmax(1) if s1 is not None else None
    ps, pm = Pst.argmax(1), Pmv.argmax(1)
    mB = w["yB"] >= 0
    yB = w["yB"][mB]
    oracle = np.where(yB == 0, 0, np.where(np.isin(yB, [1, 2]), 1 + ps[mB], 3 + pm[mB]))
    r = dict(e2e_f1_oracle_s1=f1_score(yB, oracle, average="macro"))
    if a is not None:
        pB = np.where(a == 0, 0, np.where(a == 1, 1 + ps, 3 + pm))
        r["e2e_f1"] = f1_score(yB, pB[mB], average="macro")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-days", type=int, default=0)
    ap.add_argument("--val-max-days", type=int, default=0)
    ap.add_argument("--cap", type=int, default=30000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--no-torch", action="store_true")
    ap.add_argument("--reuse-torch", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.max_days, args.val_max_days, args.epochs = args.max_days or 30, args.val_max_days or 6, 1
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "stage2_heads.log", "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(f"=== {time.strftime('%Y-%m-%d %H:%M')} {vars(args)}")

    tdir = OUT / "heads_torch"
    if not args.no_torch and not args.reuse_torch:
        cmd = [sys.executable, str(Path(__file__).with_name("stage2_torch.py")), "--out", str(tdir),
               "--runs", *STILL_RUNS, *MOVING_RUNS, "--max-days", str(args.max_days), "--val-max-days", str(args.val_max_days),
               "--epochs", str(args.epochs), "--seed", str(args.seed)] + (["--quick"] if args.quick else [])
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log(r.stdout.rstrip())
        if r.returncode != 0:
            raise RuntimeError(f"stage2_torch.py 실패 ({r.returncode})")

    tr, va = load("train", args.max_days), load("val", args.val_max_days)
    s1f = DERIVED / "stage1" / "torch" / "R3.npz"
    s1 = None
    if s1f.exists():
        d = np.load(s1f)
        if len(d["y"]) == len(va["y"]): s1 = d["P_val"].astype(np.float32)
    log("1단 연결: " + (str(s1f) if s1 is not None else "없음"))

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    hour = tr["day"] * 1000 + tr["t"] // 360
    Ftr_n = feats_for(tr, lambda X, sl: augment(X, rng, hour[sl], rotate=False))   # 방향 보존 (still)
    Ftr_r = feats_for(tr, lambda X, sl: augment(X, rng, hour[sl], rotate=True))    # 방향 무작위 (moving)
    Fva = feats_for(va, lambda X, sl: clip(X))
    srng = np.random.default_rng(args.seed + 1)
    Fsw = {k: feats_for(va, lambda X, sl, f=f: clip(f(X, srng, va["day"][sl]))) for k, f in SWAPS.items()}
    log(f"feature 계산 {time.time() - t0:.0f}s")

    magc = [c for c in Fva.columns if c.startswith(("mag_", "dmag_", "log_power", "band_"))]
    gravc = ["gx", "gy", "gz", "g_norm", "mag_std"]
    allc = [c for c in Fva.columns if c not in ("g_norm",)]
    gbm = lambda n: lgb.LGBMClassifier(n_estimators=n, learning_rate=0.05, class_weight="balanced", verbose=-1,
                                       n_jobs=args.threads, random_state=args.seed)
    specs = {   # 이름: (head, 학습 feature, 열, RealWorld만, tree 수)
        "still_feat": ("still", Ftr_n, allc, False, 300), "still_feat_rw": ("still", Ftr_n, allc, True, 300),
        "still_grav": ("still", Ftr_n, gravc, False, 100), "still_grav_rw": ("still", Ftr_n, gravc, True, 100),
        "moving_mag": ("moving", Ftr_r, magc, False, 300), "moving_feat": ("moving", Ftr_n, allc, False, 300),
    }
    probs, swaps, info = {}, {}, {}
    for name, (head, F, cols, rw, n) in specs.items():
        y = head_y(tr["y"], head)
        if rw: y = np.where(tr["ds"] == 0, y, -1)
        lab = np.flatnonzero(y >= 0)
        idx = np.sort(np.concatenate([rng.choice(lab[y[lab] == c], min(args.cap, int((y[lab] == c).sum())), replace=False)
                                      for c in range(2)]))
        clf = gbm(n).fit(F.iloc[idx][cols], y[idx])
        probs[name] = clf.predict_proba(Fva[cols]); swaps[name] = {k: clf.predict_proba(Fs[cols]) for k, Fs in Fsw.items()}
        info[name] = dict(head=head, params=int(clf.booster_.num_trees() * clf.num_leaves), macs=0, train_n=len(idx))
        g = pd.Series(clf.booster_.feature_importance("gain"), cols)
        log(f"{name} (학습 {len(idx)}) gain 상위: " + ", ".join(f"{k} {v:.0%}" for k, v in (g / g.sum()).nlargest(4).items()))
    if not args.no_torch:
        for run in STILL_RUNS + MOVING_RUNS:
            tag = run.replace(":", "_"); f = tdir / f"{tag}.npz"
            if not f.exists():
                log(f"(torch 결과 없음: {f})"); continue
            d = np.load(f)
            name = run.replace(":", "_")
            probs[name] = d["P_val"].astype(np.float32)
            swaps[name] = {k: d[f"P_{k}"].astype(np.float32) for k in SWAPS if f"P_{k}" in d.files}
            info[name] = dict(head="still" if ":still" in run else "moving", **json.loads((tdir / f"{tag}.json").read_text()))

    rows, srows = [], []
    for name, P in probs.items():
        head = info[name]["head"]
        r = eval_still(P, va) if head == "still" else eval_moving(P, va)
        rows.append(dict(model=name, head=head, params=info[name]["params"], macs=info[name]["macs"], quick=args.quick, **r))
        yh = head_y(va["y"], head); m = yh >= 0; p0 = P.argmax(1)
        for k, Ps in swaps[name].items():
            srows.append(dict(model=name, head=head, swap=k, flip=float((Ps.argmax(1)[m] != p0[m]).mean())))
    df, sw = pd.DataFrame(rows), pd.DataFrame(srows)
    df.to_csv(OUT / "heads.csv", index=False); sw.to_csv(OUT / "heads_swap.csv", index=False)

    # 연결: 모든 still head × 모든 moving head
    erows = []
    for a in [n for n in probs if info[n]["head"] == "still"]:
        for b in [n for n in probs if info[n]["head"] == "moving"]:
            erows.append(dict(still=a, moving=b, **e2e(s1, probs[a], probs[b], va)))
    # 비교 기준: stage2.py의 4-class 하나짜리 (같은 val일 때만)
    for base in ["R3_artn", "R1_artn"]:
        f = OUT / "torch" / f"{base}.npz"
        if f.exists():
            P = np.load(f)["P_val"].astype(np.float32)
            if len(P) == len(va["y"]):
                erows.append(dict(still=f"(4-class {base})", moving="", **e2e(s1, P[:, :2], P[:, 2:], va)))
    ed = pd.DataFrame(erows).sort_values("e2e_f1" if s1 is not None else "e2e_f1_oracle_s1", ascending=False)
    ed.to_csv(OUT / "heads_e2e.csv", index=False)
    flip = sw.pivot_table(index="model", columns="swap", values="flip", sort=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        st = df[df["head"] == "still"].set_index("model")[["still_bacc", "rw_still_bacc", "rw_lying", "rw_upright", "bid_w_lying", "wesad_upright", "params", "macs"]]
        mv = df[df["head"] == "moving"].set_index("model")[["moving_bacc", "recall_locomotion", "recall_vigorous", "params", "macs"]]
        log("\nstill head\n" + st.to_string() + "\n\nmoving head\n" + mv.to_string()
            + "\n\nswap flip (각 branch window)\n" + flip.to_string() + "\n\n연결 5-class F1 (상위 10)\n" + ed.head(10).to_string(index=False))
    log(f"→ {OUT}")


if __name__ == "__main__":
    main()
