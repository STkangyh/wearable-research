"""기기 흔적 augmentation과 swap test 변환.

목적: "기기 흔적 → class" 연결(예: E4 양자화 = sedentary, |acc| ≈ 1.000 g = BID = sleep)을 끊는 것.
학습 때 흔적을 class와 상관없이 무작위로 입히면, 흔적만으로는 class를 맞힐 수 없게 됩니다.
원본 데이터는 바꾸지 않습니다 (Native-first).

흔적과 범위 (train의 BID·RealWorld·WESAD 정지 window 측정과 swap test로 정함, README 4절):
  순서는 실제 기기가 신호를 만드는 순서를 따름: 방향 → gain → 대역폭 → noise → clip → 양자화
  방향      random 3D rotation                 (mode "art"만. "artn"은 방향을 건드리지 않음)
  gain      ×U(0.97, 1.03)                     정지 |acc| RealWorld 1.014, WESAD 0.987, BID 1.000
  대역폭    50% 확률로 FIR low-pass, cutoff {6, 8, 10, 12, 14} Hz   폰만 noise가 저주파
  noise     σ ~ U(0, 0.004) g                  정지 noise floor 0–0.0024 g
  clip      ±2 g (학습·평가 모두)                E4 측정 범위
  양자화    50% 확률로 1/64 g                   E4 저장 해상도
흔적 값은 group(같은 하루의 연속 window, 또는 window 1개)마다 하나로 고정합니다. 실제 기기에서
gain과 방향은 recording 동안 바뀌지 않기 때문입니다.

swap test (SWAPS): 흔적 하나만 바꾼 val window를 넣고 예측이 바뀐 비율을 봅니다.
바뀐 비율이 높을수록 router가 그 흔적으로 class를 정한다는 뜻입니다.

이 파일은 numpy만 import합니다 (r0.py가 torch 없이 씀). torch 버전은 함수 안에서 import.
"""
import numpy as np
from scipy.ndimage import convolve1d

FS = 32
GAIN = (0.97, 1.03)
NOISE_MAX = 0.004
CUTOFFS = (6, 8, 10, 12, 14)
P_LOWPASS = 0.5
P_QUANT = 0.5
CLIP = 2.0
Q = 64.0


def fir(fc, taps=31):
    """zero-phase windowed-sinc low-pass (합 1)."""
    n = np.arange(taps) - (taps - 1) / 2
    h = np.sinc(2 * fc / FS * n) * np.hamming(taps)
    return (h / h.sum()).astype(np.float32)


FIRS = {fc: fir(fc) for fc in CUTOFFS}


def rotations(n, rng):
    q, r = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    q = q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
    q[:, :, 0] *= np.sign(np.linalg.det(q))[:, None]
    return q.astype(np.float32)


def _groups(n, group):
    if group is None:
        return np.arange(n), n
    u, inv = np.unique(np.asarray(group), return_inverse=True)
    return inv, len(u)


def lowpass(X, fc):
    return convolve1d(X, FIRS[fc], axis=1, mode="reflect")


# ---------------- numpy (r0.py, swap test) ----------------
def augment(X, rng, group=None, rotate=True):
    """X: (N, 320, 3) float32 → 흔적을 무작위로 입힌 사본."""
    X = np.array(X, np.float32, copy=True)
    g, k = _groups(len(X), group)
    if rotate:
        X = np.einsum("nlc,ncd->nld", X, rotations(k, rng)[g])
    X *= rng.uniform(*GAIN, k).astype(np.float32)[g][:, None, None]
    lp = np.where(rng.random(k) < P_LOWPASS, rng.choice(CUTOFFS, k), 0)[g]
    for fc in CUTOFFS:
        m = lp == fc
        if m.any(): X[m] = lowpass(X[m], fc)
    X += rng.normal(size=X.shape).astype(np.float32) * rng.uniform(0, NOISE_MAX, k).astype(np.float32)[g][:, None, None]
    X = np.clip(X, -CLIP, CLIP)
    qm = (rng.random(k) < P_QUANT)[g]
    X[qm] = np.round(X[qm] * Q) / Q
    return X


def clip(X):
    return np.clip(X, -CLIP, CLIP)


def _swap_rot(X, rng, group):
    g, k = _groups(len(X), group)
    return np.einsum("nlc,ncd->nld", X, rotations(k, rng)[g])


SWAPS = {   # 이름: f(X, rng, group) → X. 크기는 기기 간 실제 차이 정도
    "q64": lambda X, rng, g: np.round(X * Q) / Q,
    "gain+2.5%": lambda X, rng, g: X * 1.025,
    "gain-2.5%": lambda X, rng, g: X * 0.975,
    "noise0.003": lambda X, rng, g: X + rng.normal(0, 0.003, X.shape).astype(np.float32),
    "lowpass8": lambda X, rng, g: lowpass(X, 8),
    "rotation": _swap_rot,
}


# ---------------- torch (router.py 학습 batch) ----------------
def augment_torch(x, group=None, rotate=True):
    """x: (B, 320, 3) torch float tensor (GPU 가능) → 같은 모양."""
    import torch
    import torch.nn.functional as F
    dev, B = x.device, x.shape[0]
    if group is None:
        g, k = torch.arange(B, device=dev), B
    else:
        _, g = torch.unique(group.to(dev), return_inverse=True); k = int(g.max()) + 1
    if rotate:
        R = torch.from_numpy(rotations(k, np.random.default_rng(int(torch.randint(1 << 31, (1,)))))).to(dev)
        x = torch.bmm(x, R[g])
    x = x * torch.empty(k, device=dev).uniform_(*GAIN)[g][:, None, None]
    lp = torch.where(torch.rand(k, device=dev) < P_LOWPASS,
                     torch.tensor(CUTOFFS, device=dev)[torch.randint(len(CUTOFFS), (k,), device=dev)],
                     torch.zeros(k, dtype=torch.long, device=dev))[g]
    for fc in CUTOFFS:
        m = lp == fc
        if m.any():
            h = torch.from_numpy(FIRS[fc]).to(dev).view(1, 1, -1).repeat(3, 1, 1)
            xm = F.pad(x[m].transpose(1, 2), (15, 15), mode="reflect")
            x[m] = F.conv1d(xm, h, groups=3).transpose(1, 2)
    x = x + torch.randn_like(x) * torch.empty(k, device=dev).uniform_(0, NOISE_MAX)[g][:, None, None]
    x = x.clamp(-CLIP, CLIP)
    qm = (torch.rand(k, device=dev) < P_QUANT)[g]
    x = torch.where(qm[:, None, None], torch.round(x * Q) / Q, x)
    return x
