"""Dataset shortcut probe: 같은 context 안에서 window만 보고 데이터셋(=기기)을 맞힐 수 있는지.

맞히기 쉬우면 router가 context 대신 기기 차이를 배울 위험이 큽니다 (HANDOFF 6절 "함정").
같은 context끼리만 비교하므로, 여기서 나오는 정확도는 순수하게 기기·데이터셋 차이 때문입니다.

  python probe.py                 # windows_{train,test,test_eesm19}.npz 필요 (windows.py)
  python probe.py --cap 5000      # 빠르게

probe 과제 (train subject로 학습 → test subject로 평가, balanced accuracy. 우연 수준 0.5):
  sleep        BID vs EESM19            N1–N3·REM window
  upright      RealWorld vs WESAD       RealWorld sitting·standing vs WESAD 전체
  lying-awake  RealWorld vs 수면 데이터  RealWorld lying vs BID·EESM19 W
같은 feature·전처리로 router 조건 A도 학습해서, 완화책이 context 성능을 얼마나 깎는지 같이 봅니다.

전처리 변형 (완화책 후보):
  noise σ       모든 window에 가우스 noise (g). 기기별 noise floor·quantization(E4 1/64 g) 차이를 덮음
  q64           모든 데이터를 1/64 g로 양자화 (가장 거친 기기인 WESAD E4 해상도에 맞춤). noise 뒤에 적용
  mag           |acc|에서 나온 feature만 (축 방향, 즉 기기를 차는 방향 차이 제거)
"""
import argparse, json
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import balanced_accuracy_score, f1_score
from common import DERIVED, ROUTER
from synth import SYNTH

OUT = DERIVED / "probe"
DS = {0: "realworld", 1: "wesad", 2: "bid", 3: "eesm19"}
TASKS = {   # 이름: [(라벨 0 조건), (라벨 1 조건)], 조건 = (dataset id 집합, fine label 집합)
    "sleep: BID vs EESM19": [({2}, {1, 2, 3, 4}), ({3}, {1, 2, 3, 4})],
    "upright: RealWorld vs WESAD": [({0}, {15, 16}), ({1}, {20, 21, 22, 23, 24})],
    "lying-awake: RealWorld lying vs 수면 W": [({0}, {13}), ({2, 3}, {0})],
}
BANDS = [(0, 0.5), (0.5, 3), (3, 8), (8, 16.1)]


def features(X, mag_only):
    X = X.astype(np.float32)
    m = np.linalg.norm(X, axis=2)
    dm = np.diff(m, axis=1)
    F = {"mag_mean": m.mean(1), "mag_std": m.std(1), "mag_p5": np.percentile(m, 5, axis=1),
         "mag_p95": np.percentile(m, 95, axis=1), "mag_range": np.ptp(m, axis=1),
         "dmag_mean": np.abs(dm).mean(1), "dmag_median": np.median(np.abs(dm), 1),
         "dmag_zero": (np.abs(dm) < 1e-6).mean(1), "dmag_std": dm.std(1)}
    P = np.abs(np.fft.rfft(m - m.mean(1, keepdims=True), axis=1)) ** 2
    f = np.fft.rfftfreq(m.shape[1], 1 / 32)
    tot = P[:, 1:].sum(1) + 1e-12
    F["log_power"] = np.log(tot)
    for lo, hi in BANDS:
        F[f"band_{lo}_{hi}"] = P[:, (f >= lo) & (f < hi)].sum(1) / tot
    if not mag_only:
        d = np.diff(X, axis=1)
        for i, a in enumerate("xyz"):
            F[f"{a}_mean"] = X[:, :, i].mean(1); F[f"{a}_std"] = X[:, :, i].std(1)
            F[f"d{a}_median"] = np.median(np.abs(d[:, :, i]), 1); F[f"d{a}_zero"] = (np.abs(d[:, :, i]) < 1e-6).mean(1)
    return pd.DataFrame(F)


def pick(w, conds, cap, rng):
    """조건별로 최대 cap개씩 뽑음 (purity 1인 window만). 반환: index, label"""
    idx, y = [], []
    for lab, (dss, fines) in enumerate(conds):
        m = np.isin(w["dataset"], list(dss)) & np.isin(w["fine"], list(fines)) & (w["purity"] >= 1)
        ii = np.flatnonzero(m)
        if len(ii) > cap: ii = rng.choice(ii, cap, replace=False)
        idx.append(ii); y.append(np.full(len(ii), lab))
    return np.concatenate(idx), np.concatenate(y)


def load(split):
    d = np.load(SYNTH / f"windows_{split}.npz")
    return {k: d[k] for k in d.files}


def merge(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in a}


def model():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, class_weight="balanced", verbose=-1, n_jobs=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=20000, help="조건(class)별 최대 window 수")
    ap.add_argument("--noise", type=float, nargs="*", default=[0, 0.01, 0.02])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    tr = load("train")
    te = merge(load("test"), load("test_eesm19"))
    jobs = {name: (pick(tr, conds, a.cap, rng), pick(te, conds, a.cap, rng)) for name, conds in TASKS.items()}
    ncls = len(ROUTER["A"]["classes"])
    jobs["router A (context, macro F1)"] = (
        pick(tr, [({0, 1, 2, 3}, {k for k, v in ROUTER["A"]["map"].items() if v == c}) for c in range(ncls)], a.cap, rng),
        pick(te, [({0, 1, 2, 3}, {k for k, v in ROUTER["A"]["map"].items() if v == c}) for c in range(ncls)], a.cap, rng))
    for name, ((i1, y1), (i2, y2)) in jobs.items():
        print(f"{name}: train {np.bincount(y1).tolist()}, test {np.bincount(y2).tolist()}", flush=True)

    rows, imp = [], {}
    for sigma, quant, mag_only in [(s, q, m) for s in a.noise for q in [False, True] for m in [False, True]]:
            var = f"noise {sigma:g} g" + (", q64" if quant else "") + (", mag" if mag_only else "")
            for name, ((i1, y1), (i2, y2)) in jobs.items():
                if len(np.unique(y1)) < 2 or len(np.unique(y2)) < 2:
                    continue
                nrng = np.random.default_rng([a.seed, int(sigma * 1e4)])
                X1 = tr["X"][i1].astype(np.float32); X2 = te["X"][i2].astype(np.float32)
                if sigma > 0:
                    X1 += nrng.normal(0, sigma, X1.shape).astype(np.float32)
                    X2 += nrng.normal(0, sigma, X2.shape).astype(np.float32)
                if quant:
                    X1 = np.round(X1 * 64) / 64; X2 = np.round(X2 * 64) / 64
                F1, F2 = features(X1, mag_only), features(X2, mag_only)
                clf = model().fit(F1, y1)
                p = clf.predict(F2)
                score = f1_score(y2, p, average="macro") if name.startswith("router") else balanced_accuracy_score(y2, p)
                rows.append(dict(variant=var, noise=sigma, q64=quant, mag_only=mag_only, task=name, score=score))
                if sigma == 0 and not mag_only and not quant:
                    imp[name] = pd.Series(clf.booster_.feature_importance("gain"), F1.columns).nlargest(5)
                print(f"  [{var}] {name}: {score:.3f}", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "probe_results.csv", index=False)
    tab = df.pivot_table(index="variant", columns="task", values="score", sort=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print("\n데이터셋 probe는 balanced accuracy (0.5 = 구분 못 함), router A는 macro F1 (높을수록 좋음)")
        print(tab.to_string())
    print("\nraw(noise 0, 전체 feature)에서 probe가 기댄 feature 상위 5개 (gain 비율):")
    for name, s in imp.items():
        print(f"  {name}: " + ", ".join(f"{k} {v / s.sum():.0%}" for k, v in s.items()))
    (OUT / "probe_importance.json").write_text(json.dumps({k: v.to_dict() for k, v in imp.items()}, indent=1))
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
