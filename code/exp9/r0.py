"""R0 router (feature + LightGBM). router.py가 별도 프로세스로 부름.

torch와 LightGBM을 한 프로세스에 올리면 macOS conda 환경에서 OpenMP 충돌로 segfault가 나서 분리했습니다.
이 파일은 torch를 import하지 않습니다.

  python r0.py --mode nmag --cond A --holdout none --out <run 폴더> --splits val test
"""
import argparse
import numpy as np
import lightgbm as lgb
from probe import features
from synth import SYNTH
from artifacts import augment, clip, SWAPS

NOISE = 0.01
HOLDOUT_ID = {"none": None, "realworld": 0, "wesad": 1}


def random_rotation(n, rng):
    q, r = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    q = q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
    q[:, :, 0] *= np.sign(np.linalg.det(q))[:, None]
    return q


def feats(X, mode, rng, train):
    X = X.astype(np.float32)
    if mode in ("art", "artn"):   # 학습 때만 기기 흔적을 무작위로 (artifacts.py), 평가는 ±2 g clip만
        X = augment(X, rng, None, rotate=(mode == "art")) if train else clip(X)
        return features(X, mag_only=False)
    if mode != "raw":
        X = X + rng.normal(0, NOISE, X.shape).astype(np.float32)
    if mode == "rot" and train:
        X = np.einsum("nlc,ncd->nld", X, random_rotation(len(X), rng)).astype(np.float32)
    return features(X, mag_only=(mode == "nmag"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True); ap.add_argument("--cond", default="A")
    ap.add_argument("--holdout", default="none"); ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["val"], help="확률을 저장할 평가 split")
    ap.add_argument("--max-days", type=int, default=0); ap.add_argument("--test-max-days", type=int, default=0)
    ap.add_argument("--cap", type=int, default=50000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    d = np.load(SYNTH / "windows_train.npz")
    day = d["day"]; n = int(np.searchsorted(day, a.max_days)) if a.max_days else len(day)
    y = d["y" + a.cond][:n].astype(np.int64)
    ok = y >= 0
    if HOLDOUT_ID[a.holdout] is not None:
        ok &= d["dataset"][:n] != HOLDOUT_ID[a.holdout]
    idx = []
    for c in np.unique(y[ok]):   # class별 최대 cap개
        ii = np.flatnonzero(ok & (y == c))
        idx.append(rng.choice(ii, min(len(ii), a.cap), replace=False))
    idx = np.sort(np.concatenate(idx))
    clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, class_weight="balanced",
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=a.threads)
    Fx = feats(d["X"][idx], a.mode, rng, True)
    clf.fit(Fx, y[idx])
    print(f"    R0: {len(idx)} windows, {Fx.shape[1]} features", flush=True)
    for split in a.splits:
        t = np.load(SYNTH / f"windows_{split}.npz")
        m = int(np.searchsorted(t["day"], a.test_max_days)) if a.test_max_days else len(t["day"])
        X = t["X"][:m]
        P = np.concatenate([clf.predict_proba(feats(X[i:i + 50000], a.mode, rng, False)) for i in range(0, len(X), 50000)])
        np.save(f"{a.out}/r0_probs_{split}.npy", P.astype(np.float32))
        if split == "val":   # swap test: 흔적 하나만 바꾼 val (rotation은 하루 단위로 같은 회전)
            day = t["day"][:m]
            for k, f in SWAPS.items():
                P = np.concatenate([clf.predict_proba(feats(f(X[i:i + 50000].astype(np.float32), rng, day[i:i + 50000]),
                                                            a.mode, rng, False)) for i in range(0, len(X), 50000)])
                np.save(f"{a.out}/r0_swap_{k}.npy", P.astype(np.float32))


if __name__ == "__main__":
    main()
