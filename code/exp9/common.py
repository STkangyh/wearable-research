"""9번 실험 공통: 경로, 통일 포맷, label 체계, resampling.

통일 포맷 (recording 1개 = npz 1개, `{UNIFIED}/{dataset}/{subject}__{rec}.npz`):
  acc    float32 (N, 3)  손목/forearm 가속도, 32 Hz, 단위 g. invalid 구간은 0
  valid  bool    (N,)    원본 sample이 있는 구간 (gap, non-wear 0 벡터 제외)
  fine   int16   (N,)    세부 label (아래 FINE). -1 = label 없음
  meta   str (JSON)      dataset, subject, rec, fs, t0, n, extras
  x_*                    데이터셋별 부가 신호 (원래 sampling rate 그대로. meta.extras에 rate 기록)
"""
import json, os
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt

REPO = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("DATA_ROOT", REPO / "data"))
DERIVED = Path(os.environ.get("DERIVED_ROOT", REPO / "_derived" / "exp9"))
UNIFIED = DERIVED / "unified"
FS = 32
DATASETS = ["wesad", "realworld", "bid", "eesm19"]

# 세부 label. 데이터셋끼리 겹치지 않게 번호대를 나눔
FINE = {
    -1: "none",
    0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "REM",                        # BID, EESM19 (W는 기록 중 = 침대 안)
    10: "climbingdown", 11: "climbingup", 12: "jumping", 13: "lying",    # RealWorld
    14: "running", 15: "sitting", 16: "standing", 17: "walking",
    20: "baseline", 21: "stress", 22: "amusement", 23: "meditation",     # WESAD
    24: "wesad_transient",                                               # WESAD label 0 (조건 사이 전환)
}
RW_ACTS = ["climbingdown", "climbingup", "jumping", "lying", "running", "sitting", "standing", "walking"]

# router label. HANDOFF 6절의 조건 A(3-class), 조건 B(6-class 중 학습 class 5개)
ROUTER = {
    "A": {"classes": ["sleep", "sedentary-awake", "active"],
          # 수면 데이터의 W(침대 안 깨어 있음)는 sleep expert가 계속 맡아야 하므로 sleep으로 둠
          "map": {0: 0, 1: 0, 2: 0, 3: 0, 4: 0,
                  13: 1, 15: 1, 16: 1, 20: 1, 21: 1, 22: 1, 23: 1, 24: 1,
                  10: 2, 11: 2, 12: 2, 14: 2, 17: 2}},
    "B": {"classes": ["sleep", "lying-awake", "upright-still", "locomotion", "vigorous"],
          "map": {1: 0, 2: 0, 3: 0, 4: 0,
                  0: 1, 13: 1,
                  15: 2, 16: 2, 20: 2, 21: 2, 22: 2, 23: 2, 24: 2,
                  10: 3, 11: 3, 17: 3,
                  12: 4, 14: 4}},
    # hierarchical router 1단 (Level 1 sleep/wake + Wake head still/moving를 합친 3-class).
    # 조건 A와 달리 밤중 W는 wake → still (B의 lying-awake와 같음)
    "S1": {"classes": ["sleep", "still", "moving"],
           "map": {1: 0, 2: 0, 3: 0, 4: 0,
                   0: 1, 13: 1, 15: 1, 16: 1, 20: 1, 21: 1, 22: 1, 23: 1, 24: 1,
                   10: 2, 11: 2, 12: 2, 14: 2, 17: 2}},
    # hierarchical router 2단 (깨어 있을 때만): still → lying/upright, moving → locomotion/vigorous.
    # 조건 B에서 sleep을 뺀 4-class (수면 단계는 -1 = 학습 제외, GRU 맥락으로만 봄)
    "S2": {"classes": ["lying", "upright", "locomotion", "vigorous"],
           "map": {0: 0, 13: 0,
                   15: 1, 16: 1, 20: 1, 21: 1, 22: 1, 23: 1, 24: 1,
                   10: 2, 11: 2, 17: 2,
                   12: 3, 14: 3}},
}


def router_labels(fine, cond):
    """fine label 배열 → router class index (-1 = 학습 제외)."""
    lut = np.full(64, -1, np.int16)
    for k, v in ROUTER[cond]["map"].items():
        lut[k] = v
    fine = np.asarray(fine)
    return np.where(fine >= 0, lut[np.clip(fine, 0, 63)], -1).astype(np.int16)


def resample(t, x, fs_in, fs_out=FS, max_gap=0.5, t_start=None):
    """불규칙 timestamp 신호를 fs_out 균일 grid로 바꿈.

    t: 초 단위 (정렬 안 돼 있어도 됨), x: (N, C). fs_in: 원래 nominal rate (anti-alias용).
    반환: grid 시각(초), 값 (M, C) float32, valid (M,). 원본 sample 간격이 max_gap보다 큰 구간은 invalid.
    """
    t = np.asarray(t, np.float64)
    x = np.asarray(x, np.float64).reshape(len(t), -1)
    o = np.argsort(t, kind="stable"); t, x = t[o], x[o]
    keep = np.r_[True, np.diff(t) > 0]; t, x = t[keep], x[keep]
    if fs_in > fs_out * 1.05 and len(t) > 30:   # downsampling 전에 low-pass (Nyquist의 90%)
        sos = butter(4, 0.9 * fs_out / 2, fs=fs_in, output="sos")
        x = sosfiltfilt(sos, x, axis=0)
    t0 = t[0] if t_start is None else t_start
    n = int(np.floor((t[-1] - t0) * fs_out)) + 1
    g = t0 + np.arange(max(n, 0)) / fs_out
    y = np.stack([np.interp(g, t, x[:, c]) for c in range(x.shape[1])], 1).astype(np.float32)
    i = np.clip(np.searchsorted(t, g), 1, len(t) - 1)
    valid = (t[i] - t[i - 1] <= max_gap) & (g >= t[0]) & (g <= t[-1])
    return g, y, valid


def epoch_labels(tau, labels, epoch_s=30.0, onsets=None):
    """grid 시각 tau(라벨 기준점에서의 초)마다 epoch label을 붙임. 범위 밖은 -1."""
    labels = np.asarray(labels)
    if onsets is None:
        k = np.floor(tau / epoch_s).astype(np.int64)
    else:
        onsets = np.asarray(onsets, np.float64)
        k = np.searchsorted(onsets, tau, side="right") - 1
        k = np.where((k >= 0) & (tau < onsets[np.clip(k, 0, None)] + epoch_s), k, -1)
    ok = (k >= 0) & (k < len(labels))
    out = np.full(len(tau), -1, np.int16)
    out[ok] = labels[k[ok]]
    return out


def finalize(acc, valid, fine):
    """non-wear(0 벡터)와 invalid 구간 정리."""
    valid = valid & (np.linalg.norm(acc, axis=1) > 0.1)
    acc = np.where(valid[:, None], acc, 0).astype(np.float32)
    fine = np.where(valid, fine, -1).astype(np.int16)
    return acc, valid, fine


def save_rec(dataset, subject, rec, acc, valid, fine, t0=None, extras=None, **info):
    acc, valid, fine = finalize(acc, valid, fine)
    extras = extras or {}
    meta = dict(dataset=dataset, subject=subject, rec=str(rec), fs=FS, t0=t0, n=len(acc),
                extras={k: v[1] for k, v in extras.items()}, **info)
    out = UNIFIED / dataset / f"{subject}__{rec}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, acc=acc, valid=valid, fine=fine, meta=json.dumps(meta),
                        **{f"x_{k}": v[0] for k, v in extras.items()})
    tmp.replace(out)
    return meta


def load_rec(path, extras=False):
    d = np.load(path)
    r = dict(acc=d["acc"], valid=d["valid"], fine=d["fine"], meta=json.loads(str(d["meta"])))
    if extras:
        r.update({k[2:]: d[k] for k in d.files if k.startswith("x_")})
    return r


def list_recs(dataset):
    return sorted(p for p in (UNIFIED / dataset).glob("*__*.npz") if not p.name.endswith(".tmp.npz"))
