"""stage1.py의 torch 후보 (별도 프로세스: macOS에서 LightGBM과 torch를 한 프로세스에 두면 segfault).

  minirocket  MiniRocket (Dempster 2021) 축소판. |acc| 1채널, kernel 84개(길이 9, weight −1/2),
              dilation 1–32, kernel·dilation마다 bias 4개 → PPV feature 2016개 + logistic regression
  R1          1채널 TinyCNN (router.py R1, prep magart)
  R3          1채널 TinyCNN + causal GRU (router.py R3, prep magart)

모두 학습 때 artifacts.augment_torch(rotate=False)로 기기 흔적을 무작위로 입히고 |acc|만 씁니다.
출력: {out}/{model}.npz  (P_val, P_<swap>, y) 와 {model}.json (params, macs)
"""
import argparse, json, time
from itertools import combinations
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from artifacts import augment_torch, SWAPS, CLIP
from router import load_split, train_nn, predict_windows, predict_seq, count_macs, in_channels, to_dev_X, get_batch, SeqModel

COND, NCLS, MODE = "S1", 3, "magart"


# ---------------- MiniRocket ----------------
class MiniRocket:
    DIL = (1, 2, 4, 8, 16, 32)
    NQ = 4

    def __init__(self, device, seed=0):
        W = -torch.ones(84, 1, 9)
        for i, c in enumerate(combinations(range(9), 3)):
            W[i, 0, list(c)] = 2.0
        self.W, self.dev = W.to(device), device
        self.q = torch.from_numpy(np.random.default_rng(seed).uniform(0.1, 0.9, (len(self.DIL), 84, self.NQ))).float()

    def _conv(self, x, d):   # x: (B, 1, 320) → (B, 84, 320), reflect padding (|acc| ≈ 1에 zero padding이면 경계가 튐)
        return F.conv1d(F.pad(x, (4 * d, 4 * d), mode="reflect"), self.W, dilation=d)

    def fit(self, x):   # x: (n, 1, 320) 학습 window 일부 → bias = 각 kernel 출력의 quantile
        self.b = []
        for j, d in enumerate(self.DIL):
            C = self._conv(x.to(self.dev), d).permute(1, 0, 2).reshape(84, -1).cpu()
            self.b.append(torch.stack([torch.quantile(C[k], self.q[j, k]) for k in range(84)]).to(self.dev))   # (84, NQ)
        return self

    def transform(self, x):   # (B, 1, 320) → (B, 2016) PPV
        out = []
        for j, d in enumerate(self.DIL):
            C = self._conv(x, d)
            out += [(C > self.b[j][:, q, None]).float().mean(-1) for q in range(self.NQ)]
        return torch.cat(out, 1)

    def ops(self):   # window당 덧셈 수 (weight가 −1/2라 곱셈 없이 계산 가능) + 비교
        return len(self.DIL) * 84 * 9 * 320 + len(self.DIL) * 84 * self.NQ * 320


def mr_features(mr, Xd, n, device, bs=2048):
    out = []
    with torch.no_grad():
        for i in range(0, n, bs):
            x = get_batch(Xd, np.arange(i, min(i + bs, n)), device).clamp(-CLIP, CLIP).norm(dim=-1, keepdim=True).transpose(1, 2)
            out.append(mr.transform(x.contiguous()).cpu())
    return torch.cat(out).numpy()


def run_minirocket(tr, va, swaps_X, args, device, log):
    rng = np.random.default_rng(args.seed)
    lab = np.flatnonzero(tr["y"] >= 0)
    idx = np.concatenate([rng.choice(lab[tr["y"][lab] == c], min(args.cap, (tr["y"][lab] == c).sum()), replace=False)
                          for c in range(NCLS)])
    idx.sort()
    mr = MiniRocket(device, args.seed)
    xb = get_batch(tr["X"], rng.choice(idx, 512, replace=False), device)
    mr.fit(augment_torch(xb, None, rotate=False).norm(dim=-1, keepdim=True).transpose(1, 2).contiguous())
    Ftr = []
    with torch.no_grad():
        for i in range(0, len(idx), 2048):
            x = get_batch(tr["X"], idx[i:i + 2048], device)
            x = augment_torch(x, None, rotate=False).norm(dim=-1, keepdim=True).transpose(1, 2).contiguous()
            Ftr.append(mr.transform(x).cpu())
    Ftr = torch.cat(Ftr).numpy()
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=1000, C=0.1, class_weight="balanced").fit(sc.transform(Ftr), tr["y"][idx])
    log(f"    minirocket: train {len(idx)} windows, {Ftr.shape[1]} features")
    pred = lambda Xd, n: clf.predict_proba(sc.transform(mr_features(mr, Xd, n, device))).astype(np.float32)
    P = {"val": pred(va["X"], len(va["y"]))}
    for k, Xs in swaps_X.items():
        P[k] = pred(Xs, len(va["y"]))
    return P, dict(params=int(Ftr.shape[1] * NCLS + NCLS), macs=int(Ftr.shape[1] * NCLS), ops=mr.ops())


def run_nn(name, tr, va, swaps_X, args, device, log):
    model, best = train_nn(name, MODE, tr, va, NCLS, args, device, log)
    seq = isinstance(model, SeqModel)
    pred = lambda Xd: (predict_seq(model, to_dev_X(Xd, device), va["days"], MODE, device) if seq else
                       predict_windows(model, to_dev_X(Xd, device), len(va["y"]), MODE, device))
    P = {"val": pred(va["X"])}
    for k, Xs in swaps_X.items():
        P[k] = pred(Xs)
    return P, dict(params=sum(p.numel() for p in model.parameters()), macs=count_macs(model.cpu(), in_channels(MODE)), ops=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["minirocket", "R1", "R3"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-days", type=int, default=0)
    ap.add_argument("--val-max-days", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--seq-len", type=int, default=60)
    ap.add_argument("--seq-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--cap", type=int, default=20000, help="MiniRocket 학습 window 수 (class마다)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)
    tr = load_split("train", COND, args.max_days)
    va = load_split("val", COND, args.val_max_days)
    log(f"  [torch] device={device} train {len(tr['y'])} windows, val {len(va['y'])}")
    srng = np.random.default_rng(args.seed + 1)   # stage1.py와 같은 swap (deterministic이 아닌 noise·rotation은 seed만 같음)
    swaps_X = {k: f(va["X"].astype(np.float32), srng, va["day"]).astype(np.float16) for k, f in SWAPS.items()}
    for name in args.models:
        t0 = time.time(); log(f"  [torch] --- {name}")
        P, info = (run_minirocket(tr, va, swaps_X, args, device, log) if name == "minirocket"
                   else run_nn(name, tr, va, swaps_X, args, device, log))
        info["train_min"] = (time.time() - t0) / 60
        np.savez_compressed(out / f"{name}.npz", y=va["y"], **{f"P_{k}": v.astype(np.float16) for k, v in P.items()})
        (out / f"{name}.json").write_text(json.dumps(info))
        log(f"  [torch] {name} 끝 ({info['train_min']:.1f}분)")


if __name__ == "__main__":
    main()
