"""still head(lying vs upright)에 기기별 축 맞추기(axes.py)를 적용해서 기기 간 전이를 봅니다.

stage2_heads.py에서 RealWorld만으로 학습한 still head는 같은 기기 안 0.96이지만 BID·WESAD로 옮겨지지 않았습니다.
여기서는 축을 맞추면 RealWorld에서 배운 자세 규칙이 시계(BID, WESAD)에도 통하는지 봅니다.

변형 (모두 흔적 augmentation, 방향은 아래 규칙대로):
  base        원래 축 그대로 3축 feature (stage2_heads의 still_feat)
  canon       BID 부호만 맞춘 3축 feature
  canon_roll  부호 맞춤 + 학습 때 x축 둘레 무작위 회전·x 부호 뒤집기 → 3축 feature (y, z, x 부호는 쓸 수 없게 됨)
  arm         부호 맞춤 + 처음부터 회전·부호에 무관한 feature (전완 기울기 |gx|, 움직임 크기)
  arm_stump   전완 기울기 하나로 depth 2 tree (가장 단순한 물리 규칙)
  canon2      canon + WESAD x 방향을 손 쪽으로 (axes.WESAD_FLIP, 15명 중 10명 기준). 이제 x 부호(손이 팔꿈치보다 높은지)도 의미가 있음
  canon2_xroll  canon2 + 학습 때 x축 둘레 회전만 (x 부호는 남기고 착용 방향·손목 비틀기 정보만 지움)
  arm_signed  canon2 + arm feature + 부호 있는 전완 기울기
  canon3, arm_signed3  canon2, arm_signed와 같지만 WESAD 방향을 subject별 걷기 구간으로 정함 (axes.WESAD_X_ELBOW, 자세 가정 없음).
              window별 subject가 필요해서 stage2_axes_rep.py에서만 씀
각 변형을 RealWorld만(_rw) / 전체로 학습.

평가 (val still window): 같은 기기 안 bacc (RealWorld lying vs sitting·standing), BID W → lying, WESAD → upright,
  cross = 네 recall(RealWorld lying, RealWorld upright, BID W lying, WESAD upright)의 평균. 기기 하나만 맞혀서는 높아지지 않음

  python stage2_axes.py
  python stage2_axes.py --quick
결과: $DERIVED_ROOT/stage2/axes.csv, stage2_axes.log
"""
import argparse, time
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import balanced_accuracy_score
from sklearn.tree import DecisionTreeClassifier, export_text
from probe import features
from artifacts import augment, clip
from axes import canonical, roll_augment, arm_feats, SIGN

SIGN_UNDO = lambda ds: np.vectorize(SIGN.get)(np.asarray(ds)).astype(np.float32)[:, None, None]   # canonical을 다시 하기 전에 되돌림
from stage2 import load, OUT

DS = {0: "realworld", 1: "wesad", 2: "bid"}


def still_subset(w, cap, rng, rw_only=False):
    """still window(S2 class 0 lying, 1 upright)만. 반환 index, label"""
    y = w["y"]; m = np.isin(y, [0, 1]) & (w["ds"] < 3)
    if rw_only: m &= w["ds"] == 0
    ii = np.flatnonzero(m)
    if cap:
        ii = np.concatenate([rng.choice(ii[y[ii] == c], min(cap, int((y[ii] == c).sum())), replace=False) for c in (0, 1)])
    ii = np.sort(ii)
    return ii, y[ii]


def full_feats(X):
    F = features(X, mag_only=False)
    F = F.drop(columns=[c for c in F.columns if c.endswith("_zero")])
    g = X.mean(1); n = np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
    for i, a in enumerate("xyz"):
        F[f"g{a}"] = g[:, i] / n[:, 0]
    return F


def make(variant, X, ds, train, rng, group, subj=None):
    """variant별 입력 변환 + feature. canon3, arm_signed3은 subj(window별 subject 이름) 필요"""
    X = augment(X, rng, group, rotate=False) if train else clip(X)
    if variant == "base":
        return full_feats(X)
    X = canonical(X, ds)
    if variant == "canon":
        return full_feats(X)
    if variant == "canon_roll":
        return full_feats(roll_augment(X, rng, group) if train else X)
    if variant in ("arm", "arm_stump"):
        return arm_feats(X).drop(columns=["arm_signed"])
    if variant in ("canon3", "arm_signed3"):   # WESAD x를 손 쪽으로 (subject별 걷기 기준)
        X = canonical(X * SIGN_UNDO(ds), ds, subj=subj)
        return full_feats(X) if variant == "canon3" else arm_feats(X)
    X = canonical(X * SIGN_UNDO(ds), ds, wesad_flip=True)   # WESAD x를 손 쪽으로 (다수 subject 기준)
    if variant == "canon2":
        return full_feats(X)
    if variant == "canon2_xroll":
        return full_feats(roll_augment(X, rng, group, flip_x=False) if train else X)
    return arm_feats(X)   # arm_signed


def evaluate(p, w, ii):
    y, ds = w["y"][ii], w["ds"][ii]
    rw = ds == 0
    r = dict(rw_still_bacc=balanced_accuracy_score(y[rw], p[rw]),
             rw_lying=float((p[rw & (y == 0)] == 0).mean()), rw_upright=float((p[rw & (y == 1)] == 1).mean()),
             bid_w_lying=float((p[ds == 2] == 0).mean()), wesad_upright=float((p[ds == 1] == 1).mean()))
    r["cross"] = np.mean([r["rw_lying"], r["rw_upright"], r["bid_w_lying"], r["wesad_upright"]])
    r["still_bacc"] = balanced_accuracy_score(y, p)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-days", type=int, default=0)
    ap.add_argument("--val-max-days", type=int, default=0)
    ap.add_argument("--cap", type=int, default=30000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.max_days, args.val_max_days = args.max_days or 30, args.val_max_days or 6
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "stage2_axes.log", "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(f"=== {time.strftime('%Y-%m-%d %H:%M')} {vars(args)}")
    rng = np.random.default_rng(args.seed)
    tr, va = load("train", args.max_days), load("val", args.val_max_days)
    iv, yv = still_subset(va, 0, rng)
    Xv = va["X"][iv].astype(np.float32); dsv = va["ds"][iv]

    # 축을 맞춘 뒤 전완 기울기 분포 (train): 자세마다 다르고 기기끼리 비슷해야 전이가 가능
    it, yt = still_subset(tr, 0, rng)
    sub = np.sort(rng.choice(len(it), min(60000, len(it)), replace=False))
    A = arm_feats(canonical(tr["X"][it[sub]].astype(np.float32), tr["ds"][it[sub]]))
    A["dataset"] = [DS[d] for d in tr["ds"][it[sub]]]; A["label"] = np.where(yt[sub] == 0, "lying", "upright")
    q = A.groupby(["dataset", "label"])["arm_incl"].describe(percentiles=[.1, .5, .9])[["count", "10%", "50%", "90%"]]
    with pd.option_context("display.float_format", "{:.2f}".format):
        log("전완 기울기 |gx| (train still window, 0 = 수평, 1 = 수직)\n" + q.to_string())

    rows = []
    for rw in [True, False]:
        ii, y = still_subset(tr, 0 if rw else args.cap, rng, rw_only=rw)
        X = tr["X"][ii].astype(np.float32); ds = tr["ds"][ii]
        grp = tr["day"][ii] * 1000 + tr["t"][ii] // 360
        for variant in ["base", "canon", "canon_roll", "arm", "arm_stump", "canon2", "canon2_xroll", "arm_signed"]:
            t0 = time.time()
            Ft = make(variant, X, ds, True, rng, grp)
            Fv = make(variant, Xv, dsv, False, rng, None)
            if variant == "arm_stump":
                clf = DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=args.seed).fit(Ft[["arm_incl"]], y)
                p = clf.predict(Fv[["arm_incl"]])
                log(f"arm_stump{'_rw' if rw else ''} 규칙:\n" + export_text(clf, feature_names=["arm_incl"], decimals=3))
            else:
                clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight="balanced", verbose=-1,
                                         n_jobs=args.threads, random_state=args.seed).fit(Ft, y)
                p = clf.predict(Fv)
                g = pd.Series(clf.booster_.feature_importance("gain"), Ft.columns)
                log(f"{variant}{'_rw' if rw else ''} gain 상위: " + ", ".join(f"{k} {v:.0%}" for k, v in (g / g.sum()).nlargest(4).items()))
            rows.append(dict(model=variant + ("_rw" if rw else ""), train="RealWorld만" if rw else "전체", n_train=len(ii),
                             quick=args.quick, **evaluate(p, va, iv), sec=time.time() - t0))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "axes.csv", index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        log("\n" + df.set_index("model")[["train", "n_train", "rw_still_bacc", "rw_lying", "rw_upright", "bid_w_lying",
                                         "wesad_upright", "cross", "still_bacc"]].to_string())
    log(f"→ {OUT}")


if __name__ == "__main__":
    main()
