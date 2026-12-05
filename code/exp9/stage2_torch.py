"""stage2.py의 torch 후보 (별도 프로세스: macOS에서 LightGBM과 torch를 한 프로세스에 두면 segfault).

2단: 깨어 있을 때만 켜지는 3축 모델. 4-class (common.ROUTER["S2"]): lying / upright / locomotion / vigorous.
수면 window는 label -1 (학습 제외). 시퀀스 모델은 수면 구간도 맥락으로 봄.

encoder(window 1개) × 시간 모델(window 사이) 조합:
  R1   TinyCNN (router.py)                      window 1개
  R3   TinyCNN + GRU (router.py)                하루 (causal)
  R3s  TinyCNN + selective SSM                  하루 (causal). GRU 대신 Mamba식 대각 SSM (입력에 따라 잊는 속도가 바뀜)
  B1   μBi-ConvLSTM 축소판                      window 1개. conv 2층 → window 안에서 BiLSTM → 평균
  B3   μBi-ConvLSTM + GRU                       하루 (causal)
전처리: artn (방향은 그대로 두고 gain·대역폭·noise·양자화를 무작위로). R3@art는 방향까지 무작위 (자세 정보를 지우면 얼마나 떨어지는지)

  python stage2_torch.py --out DIR --runs R1:artn R3:artn R3s:artn B1:artn B3:artn R3:art
  python stage2_torch.py --out DIR --runs R1:artn:still R1:artn:still:rw R3:art:moving   # branch별 head (stage2_heads.py)
run = 모델:전처리[:head[:rw]]
  head  still (lying vs upright, still window만 학습) / moving (locomotion vs vigorous, moving window만 학습)
  rw    RealWorld window만 학습 (같은 기기 안에서만 배우게. 평가는 전체 val)
출력: {out}/{run}.npz (P_val, P_<swap>, y), {run}.json (params, macs, train_min, val_best)
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from artifacts import SWAPS
from router import (load_split, train_nn, predict_windows, predict_seq, count_macs, in_channels, to_dev_X,
                    TinyCNN, WindowModel, SeqModel, cbr)

COND, NCLS = "S2", 4
HEADS = {"still": [0, 1], "moving": [2, 3]}   # S2 class → head class 0/1


class MicroBiConvLSTM(nn.Module):
    """μBi-ConvLSTM (Bhat 2023) 축소판: conv 2층(stride 2씩, 320 → 80) → window 안 80 step BiLSTM → 평균. 약 6k params"""
    def __init__(self, cin, ch=16, hid=16):
        super().__init__()
        self.conv = nn.Sequential(cbr(cin, ch, 5, 2), cbr(ch, ch, 5, 2))
        self.lstm = nn.LSTM(ch, hid, batch_first=True, bidirectional=True)
        self.emb = 2 * hid

    def forward(self, x):   # (B, C, 320)
        o, _ = self.lstm(self.conv(x).transpose(1, 2))
        return o.mean(1)


class SelectiveSSM(nn.Module):
    """대각 selective SSM (Mamba S6의 단순판, state = 채널마다 scalar 1개).
    h_t = a_t ⊙ h_{t-1} + (1 − a_t) ⊙ u_t,  a_t = exp(−softplus(dt(x_t)) · A),  y_t = h_t ⊙ silu(g_t)
    A를 0.02–2 범위로 두어 채널마다 기억 길이가 수십 초–수십 분으로 다름. 입력이 a_t를 바꿔서 상태 전환 때 빨리 잊을 수 있음"""
    def __init__(self, din, hid):
        super().__init__()
        self.inp, self.dt = nn.Linear(din, 2 * hid), nn.Linear(din, hid)
        self.logA = nn.Parameter(torch.log(torch.linspace(0.02, 2.0, hid)))
        self.input_size, self.hidden_size = din, hid

    def forward(self, x, h=None):   # x: (B, T, din) → (B, T, hid), h
        u, g = self.inp(x).chunk(2, -1)
        a = torch.exp(-F.softplus(self.dt(x)) * self.logA.exp())
        h = torch.zeros_like(u[:, 0]) if h is None else h
        out = []
        for t in range(x.shape[1]):
            h = a[:, t] * h + (1 - a[:, t]) * u[:, t]; out.append(h)
        return torch.stack(out, 1) * F.silu(g), h


class SSMSeqModel(SeqModel):
    def __init__(self, enc, ncls, hid=64):
        super().__init__(enc, ncls, hid)
        self.gru = SelectiveSSM(enc.emb, hid)


def build2(name, cin, ncls=NCLS):
    if name == "R1": return WindowModel(TinyCNN(cin), ncls)
    if name == "R3": return SeqModel(TinyCNN(cin), ncls)
    if name == "R3s": return SSMSeqModel(TinyCNN(cin), ncls)
    if name == "B1": return WindowModel(MicroBiConvLSTM(cin), ncls)
    if name == "B3": return SeqModel(MicroBiConvLSTM(cin), ncls)
    raise ValueError(name)


def head_labels(w, head, rw_only=False):
    """S2 label → head label (0/1, 나머지 -1). rw_only면 RealWorld 밖 window는 -1"""
    y = np.full_like(w["y"], -1)
    for k, c in enumerate(HEADS[head]):
        y[w["y"] == c] = k
    if rw_only:
        y[w["ds"] != 0] = -1
    return dict(w, y=y)


def macs_of(model, cin, ncls=NCLS):
    """window 1개당 MAC. conv·linear는 hook, LSTM·SSM은 식으로 더함"""
    enc = model.enc
    lstm = getattr(enc, "lstm", None)
    if isinstance(model, SSMSeqModel):
        g = model.gru
        base = count_macs(WindowModel(enc, ncls), cin) - enc.emb * ncls   # encoder (+ head 빼기)
        m = base + g.input_size * 3 * g.hidden_size + 4 * g.hidden_size + model.hid * ncls
    else:
        m = count_macs(model, cin)
    if lstm is not None:   # BiLSTM: 80 step × 방향 2 × 4 gate × (입력 + 은닉)
        m += 80 * 2 * 4 * lstm.hidden_size * (lstm.input_size + lstm.hidden_size)
    return int(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["R1:artn", "R3:artn", "R3s:artn", "B1:artn", "B3:artn", "R3:art"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-days", type=int, default=0)
    ap.add_argument("--val-max-days", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--seq-len", type=int, default=60)
    ap.add_argument("--seq-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min-steps", type=int, default=300, help="branch head run의 epoch당 최소 step (label이 적어서)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)
    tr = load_split("train", COND, args.max_days)
    va = load_split("val", COND, args.val_max_days)
    log(f"  [torch] device={device} train {len(tr['y'])} windows (awake {np.mean(tr['y'] >= 0):.0%}), val {len(va['y'])}")
    srng = np.random.default_rng(args.seed + 1)
    swaps_X = {k: f(va["X"].astype(np.float32), srng, va["day"]).astype(np.float16) for k, f in SWAPS.items()}
    for run in args.runs:
        name, mode, *opt = run.split(":")
        head = opt[0] if opt else None
        ncls = 2 if head else NCLS
        trr, var = (head_labels(tr, head, "rw" in opt[1:]), head_labels(va, head)) if head else (tr, va)
        torch.manual_seed(args.seed)
        t0 = time.time(); log(f"  [torch] --- {run}")
        cin = in_channels(mode)
        a = argparse.Namespace(**{**vars(args), "min_steps": args.min_steps if head else 1})   # 4-class run은 이전과 같게
        model, best = train_nn(name, mode, trr, var, ncls, a, device, log, model=build2(name, cin, ncls))
        seq = isinstance(model, SeqModel)
        pred = lambda Xd: (predict_seq(model, to_dev_X(Xd, device), va["days"], mode, device) if seq else
                           predict_windows(model, to_dev_X(Xd, device), len(va["y"]), mode, device))
        P = {"val": pred(va["X"])}
        for k, Xs in swaps_X.items():
            P[k] = pred(Xs)
        info = dict(params=sum(p.numel() for p in model.parameters()), macs=macs_of(model.cpu(), cin, ncls),
                    train_min=(time.time() - t0) / 60, val_best=best)
        tag = run.replace(":", "_")
        np.savez_compressed(out / f"{tag}.npz", y=va["y"], **{f"P_{k}": v.astype(np.float16) for k, v in P.items()})
        (out / f"{tag}.json").write_text(json.dumps(info))
        log(f"  [torch] {run} 끝 ({info['train_min']:.1f}분, params {info['params']}, MACs {info['macs']})")


if __name__ == "__main__":
    main()
