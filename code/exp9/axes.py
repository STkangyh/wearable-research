"""기기별 축 맞추기 (still branch의 기기 간 전이용).

문서와 데이터(train 정지 구간 중력 방향)로 확인한 것:
  RealWorld  Android 폰을 전완에 고정. 값 규칙 = specific force (위를 향한 축이 +1 g).
             걷기·계단에서 x 평균 −0.90 → x축이 전완 방향, +x가 손 쪽
  WESAD      Empatica E4 손목. +x = USB 단자 쪽, +y = 짧은 줄 쪽, +z = 기기 바닥(피부) 쪽 (Empatica 개발자 문서).
             정지 x 평균이 subject마다 +0.7 또는 −0.7 (15명 중 5명 반대) → x축이 전완 방향, 부호는 차는 방향에 따라 다름.
             걷기 구간 x 부호로 subject별 방향을 정함 (WESAD_X_ELBOW)
  BID        Apple Watch. +x = crown 쪽(왼손에 차면 손 쪽), +z = 화면 바깥.
             Apple은 부호 규칙이 반대 (화면이 위면 z = −1, 중력 가속도 방향). 누운 자세 z 평균이 47명 중 45명 음수로 일치
             → −1을 곱해 specific force 규칙으로 맞춤
  EESM19     GENEActiv. external test 전용이라 확인에 쓰지 않음 (그대로 둠)

맞춘 뒤에도 남는 불확실성: x(전완)의 부호(왼손/오른손, 줄 방향)와 x축 둘레 회전(손목 비틀기, 기기를 손등/손바닥 쪽에 차는지).
학습 때 roll_augment로 둘 다 무작위로 바꾸면, 모델은 전완 기울기(|중력의 x 성분|)만 쓸 수 있습니다.
"""
import numpy as np

DS_ID = {"realworld": 0, "wesad": 1, "bid": 2, "eesm19": 3}
SIGN = {0: 1.0, 1: 1.0, 2: -1.0, 3: 1.0}   # dataset id → 값 규칙 부호 (BID만 Apple 규칙이라 −1)


# WESAD의 +x(USB 쪽)는 subject 15명 중 10명이 팔꿈치 쪽으로 보임 (앉은 자세에서 손이 팔꿈치보다 낮다고 가정하면
# 정지 x 평균 +0.7 = +x가 위 = 팔꿈치 쪽). wesad_flip=True면 WESAD를 z축 둘레 180° 돌려(x, y 부호 반전) +x를 손 쪽으로 맞춤.
# 나머지 5명은 반대로 남음 (subject별로 정할 label 없는 근거가 없어서)
WESAD_FLIP = np.diag([-1.0, -1.0, 1.0]).astype(np.float32)

# 자세 가정 없이 정한 subject별 방향 (wesad_walk_orientation, 원본 E4 ACC.csv 전체에서 label 없이 찾은 걷기 window).
# 걸을 때 팔이 늘어지면 손 쪽 축이 음수 (RealWorld 걷기 x 평균 −0.90). 걷기 x 중앙값이 양수 = +x가 팔꿈치 쪽인 subject.
# 15명 모두 subject 안의 걷기 window 부호가 100% 일치했고, 정지 구간 x 부호와도 15명 모두 같았음.
WESAD_X_ELBOW = {"S2", "S5", "S6", "S7", "S8", "S9", "S10", "S13", "S15", "S16"}   # 나머지 S3, S4, S11, S14, S17은 +x가 손 쪽


def wesad_walk_orientation(root):
    """root = WESAD 원본 폴더 (S2, S3, ...). subject별 (걷기 window 수, 걷기 x 중앙값). label은 쓰지 않음"""
    import io, zipfile
    from pathlib import Path
    out, W, FS = {}, 320, 32
    for sd in sorted(Path(root).glob("S*")):
        a = np.loadtxt(io.BytesIO(zipfile.ZipFile(sd / f"{sd.name}_E4_Data.zip").read("ACC.csv")), delimiter=",", skiprows=2) / 64.0
        X = a[: len(a) // W * W].reshape(-1, W, 3)
        m = np.linalg.norm(X, axis=2); g = X.mean(1); gx = g[:, 0] / (np.linalg.norm(g, axis=1) + 1e-9)
        f = np.fft.rfftfreq(W, 1 / FS); P = np.abs(np.fft.rfft(m - m.mean(1, keepdims=True), axis=1)) ** 2
        band, tot = (f >= 1.4) & (f <= 2.6), (f >= 0.5) & (f <= 8)
        peak = f[tot][np.argmax(P[:, tot], axis=1)]
        walk = (m.std(1) > 0.08) & (m.std(1) < 0.6) & (P[:, band].sum(1) / (P[:, tot].sum(1) + 1e-9) > 0.5) & (peak >= 1.4) & (peak <= 2.6)
        out[sd.name] = (int(walk.sum()), float(np.median(gx[walk])) if walk.any() else np.nan)
    return out


def canonical(X, ds, wesad_flip=False, subj=None):
    """X: (N, 320, 3), ds: (N,) dataset id → 값 규칙을 specific force로 맞추고 (선택) WESAD x 방향을 손 쪽으로.
    wesad_flip=True: WESAD 전체를 뒤집음 (다수 기준, 자세 가정). subj(window별 subject 이름)를 주면 WESAD_X_ELBOW만 뒤집음 (걷기 기준)"""
    ds = np.asarray(ds)
    s = np.vectorize(SIGN.get)(ds).astype(np.float32)
    X = X * s[:, None, None]
    m = (ds == 1) & np.isin(np.asarray(subj), list(WESAD_X_ELBOW)) if subj is not None else (ds == 1) if wesad_flip else None
    if m is not None and m.any():
        X = X.copy(); X[m] = X[m] @ WESAD_FLIP
    return X


def roll_matrices(k, rng):
    """x축 둘레 무작위 회전 × (50% 확률로 x, y 부호 뒤집기 = z축 둘레 180°). 모두 det +1"""
    a = rng.uniform(0, 2 * np.pi, k)
    c, s = np.cos(a), np.sin(a)
    R = np.zeros((k, 3, 3), np.float32)
    R[:, 0, 0] = 1; R[:, 1, 1] = c; R[:, 1, 2] = -s; R[:, 2, 1] = s; R[:, 2, 2] = c
    flip = np.where(rng.random(k) < 0.5, -1.0, 1.0).astype(np.float32)
    F = np.zeros((k, 3, 3), np.float32); F[:, 0, 0] = flip; F[:, 1, 1] = flip; F[:, 2, 2] = 1
    return np.einsum("kij,kjl->kil", R, F)


def roll_augment(X, rng, group=None, flip_x=True):
    """flip_x=False면 x축 둘레 회전만 (전완 방향 부호 = 손이 팔꿈치보다 높은지 낮은지 정보는 남김)"""
    if group is None:
        g, k = np.arange(len(X)), len(X)
    else:
        u, g = np.unique(np.asarray(group), return_inverse=True); k = len(u)
    R = roll_matrices(k, rng) if flip_x else roll_matrices_noflip(k, rng)
    return np.einsum("nlc,ncd->nld", X, R[g])


def roll_matrices_noflip(k, rng):
    a = rng.uniform(0, 2 * np.pi, k)
    c, s = np.cos(a), np.sin(a)
    R = np.zeros((k, 3, 3), np.float32)
    R[:, 0, 0] = 1; R[:, 1, 1] = c; R[:, 1, 2] = -s; R[:, 2, 1] = s; R[:, 2, 2] = c
    return R


def arm_feats(X):
    """x축 둘레 회전에 무관한 feature (전완 기울기 + 움직임 크기). arm_signed만 x 부호에 따라 바뀜"""
    import pandas as pd
    g = X.mean(1); n = np.linalg.norm(g, axis=1) + 1e-9
    ax = np.abs(g[:, 0]) / n                                   # 전완 기울기: 0 = 수평, 1 = 수직
    m = np.linalg.norm(X, axis=2)
    xs = X[:, :, 0]; r = np.linalg.norm(X[:, :, 1:], axis=2)   # 전완 방향 성분, 그에 수직인 성분 크기
    gx = g[:, 0] / n                                           # 부호 있는 전완 기울기 (+ = 손이 팔꿈치보다 높음, 축을 맞춘 뒤에만 의미)
    return pd.DataFrame({"arm_incl": ax, "arm_signed": gx, "arm_angle": np.degrees(np.arcsin(np.clip(ax, 0, 1))),
                         "x_abs_std": np.abs(xs).std(1), "radial_mean": r.mean(1) / n, "radial_std": r.std(1),
                         "mag_std": m.std(1), "mag_p95": np.percentile(m, 95, axis=1)})
