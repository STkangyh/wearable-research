"""Router 학습·평가: R0–R4 × 전처리 × 데이터셋 holdout.

  R0  feature 20여 개 + LightGBM (probe.py와 같은 feature)
  R1  tiny 1D-CNN                         window 1개만 봄
  R2  ResNet1D                            window 1개만 봄
  R3  R1 encoder + causal GRU             과거 window 흐름을 봄 (학습은 T개씩 잘라서, 평가는 하루 전체를 순서대로)
  R4  R2 encoder + causal GRU

전처리 (--prep, probe.py 결과 근거):
  raw   원본 3축
  nmag  noise 0.01 g 후 |acc| 1채널         (probe 기본 완화책)
  rot   noise 0.01 g, 3축, 학습 때만 random 3D rotation

holdout (--holdout): 해당 데이터셋 window의 label을 학습에서 숨김 (입력에서 빼지는 않음. R3/R4는 앞뒤 맥락으로 봄)
  none / eesm19 (sleep을 BID로만 학습 → test_eesm19로 기기 일반화 확인) / wesad (sedentary를 RealWorld로만 학습)

smoothing (평가 때 모두 causal = 실시간으로 가능한 것만):
  none / hmm (train label 전이행렬로 forward filtering) / hyst (새 class가 3 window(30 s) 연속일 때만 전환)

  python router.py                                   # 전부 (R0–R4 × raw,nmag,rot × none,eesm19)
  python router.py --models R1 R3 --prep nmag --epochs 3
  python router.py --quick                           # Mac 동작 확인용 (하루 일부, 1 epoch)

결과: $DERIVED_ROOT/router/results.csv (실행마다 행 추가), run별 폴더에 model.pt와 test 확률(probs_<split>.npz)
"""
import argparse, json, os, time
from pathlib import Path
import subprocess, sys
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score
from common import DERIVED, ROUTER
from synth import SYNTH

OUT = DERIVED / "router"
DS_NAMES = ["realworld", "wesad", "bid", "eesm19"]
HOLDOUT_ID = {"none": None, "realworld": 0, "wesad": 1, "bid": 2, "eesm19": 3}
NOISE = 0.01


# ---------------- 데이터 ----------------
def load_split(split, cond, max_days=0):
    d = np.load(SYNTH / f"windows_{split}.npz")
    day = d["day"]
    keep = slice(None) if not max_days else slice(0, int(np.searchsorted(day, max_days)))   # day는 오름차순 저장
    w = dict(X=d["X"][keep], y=d["y" + cond][keep].astype(np.int64), ds=d["dataset"][keep].astype(np.int64),
             day=day[keep].astype(np.int64))
    u, start, cnt = np.unique(w["day"], return_index=True, return_counts=True)
    assert np.all(np.diff(start) > 0), "window가 day 순서대로 저장돼 있어야 함"
    w["days"] = list(zip(start, start + cnt))
    return w


def transition_matrix(w, ncls):
    A = np.ones((ncls, ncls))   # Laplace
    for s, e in w["days"]:
        y = w["y"][s:e]; a, b = y[:-1], y[1:]
        ok = (a >= 0) & (b >= 0)
        np.add.at(A, (a[ok], b[ok]), 1)
    return A / A.sum(1, keepdims=True)


# ---------------- 전처리 (GPU에서 batch 단위) ----------------
def random_rotation(n, device):
    q, r = torch.linalg.qr(torch.randn(n, 3, 3))   # CPU에서 계산 (MPS에는 QR이 없음). 3×3이라 비용 무시할 수준
    q = q * torch.sign(torch.diagonal(r, dim1=1, dim2=2)).unsqueeze(1)
    det = torch.linalg.det(q)
    q[:, :, 0] *= det.sign().unsqueeze(1)   # det = +1 (반사 제외)
    return q.to(device)


def prep(x, mode, train):
    """x: (B, 320, 3) float → (B, C, 320)"""
    if mode != "raw":
        x = x + NOISE * torch.randn_like(x)
    if mode == "rot" and train:
        x = torch.bmm(x, random_rotation(x.shape[0], x.device))
    if mode == "nmag":
        x = x.norm(dim=-1, keepdim=True)
    return x.transpose(1, 2).contiguous()


def in_channels(mode):
    return 1 if mode == "nmag" else 3


# ---------------- 모델 ----------------
def cbr(cin, cout, k, s):
    return nn.Sequential(nn.Conv1d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm1d(cout), nn.ReLU(inplace=True))


class TinyCNN(nn.Module):   # R1 encoder, 약 15k params, window당 0.6M MACs
    def __init__(self, cin, emb=64):
        super().__init__()
        self.net = nn.Sequential(cbr(cin, 16, 7, 2), cbr(16, 32, 5, 2), cbr(32, 32, 5, 2), cbr(32, emb, 3, 2))
        self.emb = emb

    def forward(self, x):
        return self.net(x).mean(-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, s):
        super().__init__()
        self.a = cbr(cin, cout, 5, s)
        self.b = nn.Sequential(nn.Conv1d(cout, cout, 5, 1, 2, bias=False), nn.BatchNorm1d(cout))
        self.skip = nn.Identity() if (cin == cout and s == 1) else nn.Sequential(
            nn.Conv1d(cin, cout, 1, s, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x):
        return F.relu(self.b(self.a(x)) + self.skip(x))


class ResNet1D(nn.Module):   # R2 encoder, 약 320k params, window당 6.9M MACs
    def __init__(self, cin, emb=96):
        super().__init__()
        ch = [32, 32, 48, 64, emb]
        layers = [cbr(cin, ch[0], 7, 2)]
        for i in range(4):
            layers += [ResBlock(ch[i], ch[i + 1], 2), ResBlock(ch[i + 1], ch[i + 1], 1)]
        self.net = nn.Sequential(*layers)
        self.emb = emb

    def forward(self, x):
        return self.net(x).mean(-1)


class WindowModel(nn.Module):
    def __init__(self, enc, ncls):
        super().__init__()
        self.enc, self.head = enc, nn.Linear(enc.emb, ncls)

    def forward(self, x):   # (B, C, L)
        return self.head(self.enc(x))


class SeqModel(nn.Module):
    def __init__(self, enc, ncls, hid=64):
        super().__init__()
        self.enc, self.gru, self.head = enc, nn.GRU(enc.emb, hid, batch_first=True), nn.Linear(hid, ncls)
        self.hid = hid

    def forward(self, x, h=None):   # x: (B, T, C, L)
        B, T = x.shape[:2]
        e = self.enc(x.flatten(0, 1)).view(B, T, -1)
        o, h = self.gru(e, h)
        return self.head(o), h


def build(name, cin, ncls):
    if name == "R1": return WindowModel(TinyCNN(cin), ncls)
    if name == "R2": return WindowModel(ResNet1D(cin), ncls)
    if name == "R3": return SeqModel(TinyCNN(cin), ncls)
    if name == "R4": return SeqModel(ResNet1D(cin), ncls)
    raise ValueError(name)


def count_macs(model, cin):
    """window 1개 추론당 MAC (Conv1d, Linear, GRU 1 step)."""
    macs = [0]
    def hook(m, inp, out):
        if isinstance(m, nn.Conv1d):
            macs[0] += out.numel() * (m.in_channels // m.groups) * m.kernel_size[0]
        elif isinstance(m, nn.Linear):
            macs[0] += out.numel() // out.shape[-1] * m.in_features * m.out_features
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv1d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        x = torch.zeros(1, cin, 320)
        if isinstance(model, SeqModel):
            model.head(torch.zeros(1, model.hid)); model.enc(x)
            g = model.gru; macs[0] += 3 * (g.input_size * g.hidden_size + g.hidden_size ** 2)
        else:
            model(x)
    for h in hs: h.remove()
    return macs[0]


# ---------------- 학습 ----------------
def class_weights(y, ncls):
    c = np.bincount(y[y >= 0], minlength=ncls).astype(float)
    w = c.sum() / (ncls * np.maximum(c, 1))
    return torch.tensor(w, dtype=torch.float32)


def to_dev_X(X, device):
    # float16 그대로 GPU에 올림 (train 약 1.7 GB). CPU/MPS면 numpy에서 batch마다 꺼냄
    return torch.from_numpy(X).to(device) if device.type == "cuda" else X


def get_batch(Xd, idx, device):
    if isinstance(Xd, torch.Tensor):
        return Xd[torch.as_tensor(idx, device=device)].float()
    return torch.from_numpy(Xd[idx].astype(np.float32)).to(device)


def predict_windows(model, Xd, n, mode, device, bs=4096):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, n, bs):
            x = prep(get_batch(Xd, np.arange(i, min(i + bs, n)), device), mode, False)
            out.append(F.softmax(model(x).float(), -1).cpu())
    return torch.cat(out).numpy()


def predict_seq(model, Xd, days, mode, device, chunk=2048):
    model.eval(); n = days[-1][1]; P = np.zeros((n, model.head.out_features), np.float32)
    with torch.no_grad():
        for s, e in days:   # 하루씩 처음부터 끝까지 순서대로 (causal)
            h = None
            for a in range(s, e, chunk):
                b = min(a + chunk, e)
                x = prep(get_batch(Xd, np.arange(a, b), device), mode, False).unsqueeze(0)
                o, h = model(x, h)
                P[a:b] = F.softmax(o[0].float(), -1).cpu().numpy()
    return P


def macro_f1(y, p):
    m = y >= 0
    return f1_score(y[m], p[m], average="macro") if m.any() else np.nan


def train_nn(name, mode, tr, va, ncls, args, device, log):
    cin = in_channels(mode)
    model = build(name, cin, ncls).to(device)
    cw = class_weights(tr["y"], ncls).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    Xd = to_dev_X(tr["X"], device); Xv = to_dev_X(va["X"], device)
    lab = np.flatnonzero(tr["y"] >= 0)
    seq = isinstance(model, SeqModel)
    T, B = args.seq_len, (args.seq_batch if seq else args.batch)
    steps = max(1, len(lab) // (B * T if seq else B))
    if args.quick: steps = min(steps, 50)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps * args.epochs)
    ytr = torch.as_tensor(tr["y"], device=device)
    dstart = np.array([s for s, e in tr["days"] if e - s >= T]); dlen = np.array([e - s for s, e in tr["days"] if e - s >= T])
    rng = np.random.default_rng(args.seed)
    use_amp = device.type == "cuda"
    best, best_state = -1, None
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); tot = 0
        perm = rng.permutation(lab)
        for it in range(steps):
            if seq:   # 하루 안의 연속 T window를 B개
                k = rng.integers(len(dstart), size=B)
                st = dstart[k] + (rng.random(B) * (dlen[k] - T + 1)).astype(int)
                idx = (st[:, None] + np.arange(T)[None]).ravel()
            else:
                idx = perm[(it * B) % len(perm):][:B]
            x = prep(get_batch(Xd, idx, device), mode, True)
            y = ytr[torch.as_tensor(idx, device=device)]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                if seq:
                    o, _ = model(x.view(B, T, *x.shape[1:]))
                    loss = F.cross_entropy(o.reshape(-1, ncls).float(), y, weight=cw, ignore_index=-1)
                else:
                    loss = F.cross_entropy(model(x).float(), y, weight=cw, ignore_index=-1)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        Pv = predict_seq(model, Xv, va["days"], mode, device) if seq else predict_windows(model, Xv, len(va["y"]), mode, device)
        f = macro_f1(va["y"], Pv.argmax(1))
        log(f"    epoch {ep + 1}/{args.epochs} loss {tot / steps:.4f} val macroF1 {f:.4f} ({time.time() - t0:.0f}s)")
        if f > best:
            best, best_state = f, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best


# ---------------- R0 (별도 프로세스: r0.py) ----------------
def run_r0(mode, hold, args, run_dir, val_day_file, log):
    cmd = [sys.executable, str(Path(__file__).with_name("r0.py")), "--mode", mode, "--cond", args.cond, "--holdout", hold,
           "--out", str(run_dir), "--val-days", str(val_day_file), "--cap", str(args.r0_cap), "--seed", str(args.seed),
           "--threads", str(args.threads)]
    if args.quick: cmd += ["--max-days", "30", "--test-max-days", "4"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"r0.py 실패 ({r.returncode}): {r.stderr[-2000:]}")
    log(r.stdout.rstrip())
    return {s: np.load(run_dir / f"r0_probs_{s}.npy") for s in ["test", "test_eesm19"]}


# ---------------- smoothing ----------------
def smooth(P, days, method, A=None, k=3):
    if method == "none":
        return P.argmax(1)
    out = np.empty(len(P), np.int64)
    for s, e in days:
        if method == "hmm":   # causal forward filtering
            a = np.full(P.shape[1], 1 / P.shape[1])
            for t in range(s, e):
                a = (a @ A) * (P[t] + 1e-6); a /= a.sum(); out[t] = a.argmax()
        elif method == "hyst":
            state, cand, run = P[s].argmax(), -1, 0
            for t in range(s, e):
                c = P[t].argmax()
                if c == state: run = 0
                else:
                    run = run + 1 if c == cand else 1; cand = c
                    if run >= k: state, run = c, 0
                out[t] = state
    return out


def evaluate(P, w, A, classes):
    rows = []
    for sm in ["none", "hmm", "hyst"]:
        p = smooth(P, w["days"], sm, A)
        m = w["y"] >= 0
        r = dict(smoothing=sm, macro_f1=macro_f1(w["y"], p), acc=float((p[m] == w["y"][m]).mean()))
        for c, name in enumerate(classes):
            mc = w["y"] == c
            r[f"recall_{name}"] = float((p[mc] == c).mean()) if mc.any() else np.nan
        for i, dn in enumerate(DS_NAMES):   # 출처별 정확도: shortcut이면 holdout 출처에서 크게 떨어짐
            md = m & (w["ds"] == i)
            r[f"acc_{dn}"] = float((p[md] == w["y"][md]).mean()) if md.any() else np.nan
        # 전환 횟수 (시간당): 깜빡임이 많으면 센서 on/off가 잦아짐
        sw = sum(int((np.diff(p[s:e]) != 0).sum()) for s, e in w["days"])
        r["switches_per_h"] = sw / (len(p) * 10 / 3600)
        rows.append(r)
    return rows


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["R0", "R1", "R2", "R3", "R4"])
    ap.add_argument("--prep", nargs="*", default=["raw", "nmag", "rot"])
    ap.add_argument("--holdout", nargs="*", default=["none", "eesm19"])
    ap.add_argument("--cond", default="A", choices=["A", "B"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--seq-len", type=int, default=60, help="R3/R4 학습 시퀀스 길이 (window 수, 60 = 10분)")
    ap.add_argument("--seq-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--r0-cap", type=int, default=50000)
    ap.add_argument("--val-frac", type=float, default=0.1, help="train 하루 중 validation 비율 (epoch 선택용)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--quick", action="store_true", help="Mac 동작 확인: day 일부, epoch 1, step 50")
    args = ap.parse_args()
    torch.set_num_threads(args.threads); torch.manual_seed(args.seed)
    if args.quick: args.epochs = 1
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    classes = ROUTER[args.cond]["classes"]; ncls = len(classes)
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "router.log", "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(f"=== {time.strftime('%Y-%m-%d %H:%M')} device={device} cond={args.cond} models={args.models} prep={args.prep} holdout={args.holdout}")

    md = 30 if args.quick else 0
    full = load_split("train", args.cond, md)
    tests = {s: load_split(s, args.cond, 4 if args.quick else 0) for s in ["test", "test_eesm19"]}
    # validation: train 하루 중 일부 (subject는 train과 겹침. epoch 선택에만 씀)
    rng = np.random.default_rng(args.seed)
    nday = len(full["days"]); vday = set(rng.choice(nday, max(1, int(nday * args.val_frac)), replace=False).tolist())
    def subset(w, day_ids):
        idx = np.concatenate([np.arange(*w["days"][d]) for d in sorted(day_ids)])
        s = dict(X=w["X"][idx], y=w["y"][idx].copy(), ds=w["ds"][idx], day=w["day"][idx])
        _, st, cnt = np.unique(s["day"], return_index=True, return_counts=True); s["days"] = list(zip(st, st + cnt))
        return s
    tr0 = subset(full, set(range(nday)) - vday); va = subset(full, vday)
    val_day_file = OUT / "val_days.json"   # r0.py가 같은 validation 하루를 빼도록 (day 번호)
    val_day_file.write_text(json.dumps(sorted(int(full["day"][full["days"][i][0]]) for i in vday))); del full
    A = transition_matrix(tr0, ncls)
    log(f"train {len(tr0['y'])} windows ({nday - len(vday)} days), val {len(va['y'])}, "
        + ", ".join(f"{s} {len(w['y'])}" for s, w in tests.items()))

    rows = []
    for hold in args.holdout:
        tr = dict(tr0); tr["y"] = tr0["y"].copy()
        if HOLDOUT_ID[hold] is not None:
            tr["y"][tr["ds"] == HOLDOUT_ID[hold]] = -1
        for mode in args.prep:
            for name in args.models:
                run = f"{args.cond}_{name}_{mode}_ho-{hold}"
                log(f"--- {run}")
                t0 = time.time()
                (OUT / run).mkdir(exist_ok=True)
                if name == "R0":
                    probs = run_r0(mode, hold, args, OUT / run, val_day_file, log)
                    params, macs = np.nan, np.nan
                else:
                    model, vbest = train_nn(name, mode, tr, va, ncls, args, device, log)
                    seq = isinstance(model, SeqModel)
                    probs = {s: (predict_seq(model, to_dev_X(w["X"], device), w["days"], mode, device) if seq else
                                 predict_windows(model, to_dev_X(w["X"], device), len(w["y"]), mode, device))
                             for s, w in tests.items()}
                    params = sum(p.numel() for p in model.parameters())
                    macs = count_macs(model.cpu(), in_channels(mode))
                    (OUT / run).mkdir(exist_ok=True); torch.save(model.state_dict(), OUT / run / "model.pt")
                (OUT / run).mkdir(exist_ok=True)
                for s, P in probs.items():
                    np.savez_compressed(OUT / run / f"probs_{s}.npz", P=P.astype(np.float16), y=tests[s]["y"])
                for s, w in tests.items():
                    for r in evaluate(probs[s], w, A, classes):
                        rows.append(dict(run=run, cond=args.cond, model=name, prep=mode, holdout=hold, split=s,
                                         params=params, macs=macs, train_min=(time.time() - t0) / 60, quick=args.quick, **r))
                        if r["smoothing"] == "none":
                            log(f"    {s}: macroF1 {r['macro_f1']:.3f} acc {r['acc']:.3f} "
                                + " ".join(f"{dn} {r['acc_' + dn]:.3f}" for dn in DS_NAMES if not np.isnan(r['acc_' + dn])))
                pd.DataFrame(rows).to_csv(OUT / f"results_{args.cond}.csv", mode="w", index=False)   # 중간 저장
    df = pd.DataFrame(rows)
    res = OUT / "results.csv"
    df.to_csv(res, mode="a", index=False, header=not res.exists())
    summary = df[df.smoothing.isin(["none", "hmm"])].pivot_table(
        index=["model", "prep"], columns=["holdout", "split", "smoothing"], values="macro_f1", sort=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        log("\nmacro F1 (holdout / split / smoothing)\n" + summary.to_string())
        log("\n" + df.groupby("model")[["params", "macs"]].first().to_string())
    log(f"→ {OUT}")


if __name__ == "__main__":
    main()
