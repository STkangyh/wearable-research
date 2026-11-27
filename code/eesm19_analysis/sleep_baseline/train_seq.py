"""Night 단위 sequence model: epoch feature 시퀀스 -> BiGRU -> epoch별 stage. LOSO, 3 seeds."""
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, balanced_accuracy_score
torch.set_num_threads(2)
df = pd.read_pickle("epoch_features.pkl")
META = ["sub", "ses", "epoch", "onset", "y1", "y2", "offset_h", "light", "temp", "mag_mean", "rel_pos"]
# 원시 epoch feature만 사용 (rolling context는 GRU가 학습)
FEATS = [c for c in df.columns if c not in META and not any(c.endswith(s) for s in ["_m5","_m11","_m21","_m41","_x5","_x11","_x21","_x41"])]
TASKS = {"2c W/S": {1:0,2:1,3:1,4:1,5:1}, "3c W/NREM/REM": {1:0,2:2,3:1,4:1,5:1},
         "4c W/Light/Deep/REM": {1:0,2:3,3:1,4:1,5:2}, "5c W/N1/N2/N3/REM": {1:0,2:4,3:1,4:2,5:3}}
class Net(nn.Module):
    def __init__(s, d, k, h=32):
        super().__init__()
        s.inp = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(0.2))
        s.gru = nn.GRU(h, h, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        s.out = nn.Linear(2 * h, k)
    def forward(s, x): return s.out(s.gru(s.inp(x))[0])
def nights(d, mp, mu, sd):
    out = []
    for _, g in d.groupby(["sub", "ses"]):
        x = ((g[FEATS].fillna(0).to_numpy() - mu) / sd).astype(np.float32)
        y = g.y1.map(mp).fillna(-1).astype(int).to_numpy()   # code 7 -> -1 (ignore)
        out.append((torch.tensor(x), torch.tensor(y), g.index.to_numpy()))
    return out
rows, allpred = [], {}
for task, mp in TASKS.items():
    k = len(set(mp.values())); P = {}
    for seed in range(3):
        for test_sub in ["sub-019", "sub-020"]:
            torch.manual_seed(seed); np.random.seed(seed)
            tr = df[df["sub"] != test_sub]; te = df[df["sub"] == test_sub]
            mu = tr[FEATS].fillna(0).mean().to_numpy(); sd = tr[FEATS].fillna(0).std().to_numpy() + 1e-6
            TR, TE = nights(tr, mp, mu, sd), nights(te, mp, mu, sd)
            ycat = torch.cat([y for _, y, _ in TR]); ycat = ycat[ycat >= 0]
            w = torch.tensor(len(ycat) / (k * np.bincount(ycat.numpy(), minlength=k).clip(1)), dtype=torch.float32)
            net = Net(len(FEATS), k); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
            lossf = nn.CrossEntropyLoss(weight=w, ignore_index=-1)
            for it in range(600):
                xb, yb = [], []
                for _ in range(16):   # random 1h crop (120 epochs)
                    x, y, _ = TR[np.random.randint(len(TR))]; L = 120; s0 = np.random.randint(0, len(x) - L)
                    xx = x[s0:s0+L] + 0.05 * torch.randn(L, x.shape[1]); xb.append(xx); yb.append(y[s0:s0+L])
                net.train(); loss = lossf(net(torch.stack(xb)).reshape(-1, k), torch.stack(yb).reshape(-1))
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                for x, y, idx in TE:
                    pr = torch.softmax(net(x[None])[0], -1).numpy()
                    for i, p in zip(idx, pr): P[i] = P.get(i, 0) + p
    idx = np.array(sorted(P)); prob = np.stack([P[i] for i in idx]); pred = prob.argmax(1)
    y = df.loc[idx, "y1"].map(mp); keep = y.notna().to_numpy()
    yy, pp = y[keep].astype(int).to_numpy(), pred[keep]; subs = df.loc[idx, "sub"].to_numpy()[keep]
    r = dict(task=task, model="BiGRU (seq, 3-seed ens.)", acc=accuracy_score(yy, pp), bacc=balanced_accuracy_score(yy, pp),
             mf1=f1_score(yy, pp, average="macro"), kappa=cohen_kappa_score(yy, pp))
    for s in ["sub-019", "sub-020"]: r[f"kappa_{s}"] = cohen_kappa_score(yy[subs == s], pp[subs == s])
    rows.append(r); allpred[task] = pd.Series(pred, index=idx)
    print(pd.DataFrame([r]).round(3).to_string(index=False), flush=True)
pd.DataFrame(rows).to_csv("results_seq.csv", index=False); pd.to_pickle(allpred, "preds_seq.pkl")
n_params = sum(p.numel() for p in Net(len(FEATS), 5).parameters()); print("params:", n_params, "input feats:", len(FEATS))
