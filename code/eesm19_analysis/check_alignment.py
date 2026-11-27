"""actigraphy 움직임과 Wake(code 1) 구간의 상관이 최대가 되는 시간 shift 탐색."""
import sys, numpy as np, pandas as pd
from pathlib import Path
root = Path(sys.argv[1])
for sub in ["sub-019", "sub-020"]:
    st = pd.read_csv(root/sub/f"{sub}_sessions.tsv", sep="\t")
    for ses in [1, 2, 3, 4]:
        tag = f"{sub}_ses-{ses:03d}"
        start = float(st.loc[st.sessionNumber == ses, "sessionsStartTime"].iloc[0])
        a = pd.read_csv(root/sub/f"ses-{ses:03d}/beh/{tag}_task-sleep_acq-acti_physio.tsv.gz", sep="\t")
        t = (a.iloc[:, 0].to_numpy() - start) * 86400.0
        mag = np.linalg.norm(a[["xacc", "yacc", "zacc"]].to_numpy(float), axis=1)
        # 30s bins over the whole actigraphy, indexed by seconds from rec start
        b0 = np.floor(t[0] / 30) * 30
        idx = ((t - b0) // 30).astype(int)
        act = pd.Series(mag).groupby(idx).std().reindex(range(idx.max() + 1)).to_numpy()
        act = np.log(act + 1e-4)
        s = pd.read_csv(root/sub/f"ses-{ses:03d}/eeg/{tag}_task-sleep_acq-scoring1_events.tsv", sep="\t")
        wake = (s.iloc[:, 2] == 1).astype(float).to_numpy()
        base = ((s.onset.to_numpy() - b0) // 30).astype(int)
        res = []
        for lag in range(-240, 241):  # ±2h, 30s step
            j = base + lag
            ok = (j >= 0) & (j < len(act))
            if ok.sum() < 0.9 * len(base): continue
            x = act[j[ok]]; y = wake[ok]; m = ~np.isnan(x)
            res.append((lag * 30, np.corrcoef(x[m], y[m])[0, 1]))
        res = np.array(res); k = np.nanargmax(res[:, 1])
        r0 = res[res[:, 0] == 0, 1]
        print(f"{tag}: best shift {res[k,0]/60:+.1f} min (r={res[k,1]:.2f}), r at 0 = {r0[0] if len(r0) else float('nan'):.2f}", flush=True)
