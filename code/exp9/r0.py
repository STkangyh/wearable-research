"""R0 router (feature + LightGBM). router.py가 별도 프로세스로 부름.

torch와 LightGBM을 한 프로세스에 올리면 macOS conda 환경에서 OpenMP 충돌로 segfault가 나서 분리했습니다.
이 파일은 torch를 import하지 않습니다.

  python r0.py --mode nmag --cond A --holdout eesm19 --out <run 폴더> --val-days <json>
"""
import argparse, json
import numpy as np
import lightgbm as lgb
from probe import features
from synth import SYNTH

NOISE = 0.01
HOLDOUT_ID = {"none": None, "realworld": 0, "wesad": 1, "bid": 2, "eesm19": 3}


def random_rotation(n, rng):
    q, r = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    q = q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
    q[:, :, 0] *= np.sign(np.linalg.det(q))[:, None]
    return q


def feats(X, mode, rng, train):
    X = X.astype(np.float32)
    if mode != "raw":
        X = X + rng.normal(0, NOISE, X.shape).astype(np.float32)
    if mode == "rot" and train:
        X = np.einsum("nlc,ncd->nld", X, random_rotation(len(X), rng)).astype(np.float32)
    return features(X, mag_only=(mode == "nmag"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True); ap.add_argument("--cond", default="A")
    ap.add_argument("--holdout", default="none"); ap.add_argument("--out", required=True)
    ap.add_argument("--val-days", required=True, help="validation으로 뺀 train day 번호 JSON 파일")
    ap.add_argument("--max-days", type=int, default=0); ap.add_argument("--test-max-days", type=int, default=0)
    ap.add_argument("--cap", type=int, default=50000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    d = np.load(SYNTH / "windows_train.npz")
    day = d["day"]; n = int(np.searchsorted(day, a.max_days)) if a.max_days else len(day)
    y = d["y" + a.cond][:n].astype(np.int64)
    ok = (y >= 0) & ~np.isin(day[:n], json.load(open(a.val_days)))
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
    for split in ["test", "test_eesm19"]:
        t = np.load(SYNTH / f"windows_{split}.npz")
        m = int(np.searchsorted(t["day"], a.test_max_days)) if a.test_max_days else len(t["day"])
        X = t["X"][:m]
        P = np.concatenate([clf.predict_proba(feats(X[i:i + 50000], a.mode, rng, False)) for i in range(0, len(X), 50000)])
        np.save(f"{a.out}/r0_probs_{split}.npy", P.astype(np.float32))


if __name__ == "__main__":
    main()
