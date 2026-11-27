"""EESM19 PSG nights: actigraphy(100Hz)를 30s scoring epoch에 맞춰 feature 추출."""
import gzip, sys, numpy as np, pandas as pd
from pathlib import Path
root = Path(sys.argv[1]); out = Path(sys.argv[2])
rows = []
for sub in ["sub-019", "sub-020"]:
    ses_tab = pd.read_csv(root/sub/f"{sub}_sessions.tsv", sep="\t")
    for ses in [1, 2, 3, 4]:
        tag = f"{sub}_ses-{ses:03d}"
        start = float(ses_tab.loc[ses_tab.sessionNumber == ses, "sessionsStartTime"].iloc[0])
        acti = pd.read_csv(root/sub/f"ses-{ses:03d}/beh/{tag}_task-sleep_acq-acti_physio.tsv.gz", sep="\t")
        t = (acti.iloc[:, 0].to_numpy() - start) * 86400.0  # recording start 기준 초
        xyz = acti[["xacc", "yacc", "zacc"]].to_numpy(float)
        mag = np.linalg.norm(xyz, axis=1)
        enmo = np.maximum(mag - 1.0, 0)
        s1 = pd.read_csv(root/sub/f"ses-{ses:03d}/eeg/{tag}_task-sleep_acq-scoring1_events.tsv", sep="\t")
        s2 = pd.read_csv(root/sub/f"ses-{ses:03d}/eeg/{tag}_task-sleep_acq-scoring2_events.tsv", sep="\t")
        lab2 = dict(zip(np.round(s2.onset, 1), s2.iloc[:, 2]))
        lo = np.searchsorted(t, s1.onset.to_numpy()); hi = np.searchsorted(t, s1.onset.to_numpy() + 30)
        for i, (on, lab) in enumerate(zip(s1.onset, s1.iloc[:, 2])):
            a, b = lo[i], hi[i]
            seg = slice(a, b)
            n = b - a
            rows.append(dict(sub=sub, ses=ses, epoch=i, onset=on, stage1=lab,
                             stage2=lab2.get(round(on, 1), np.nan), n=n,
                             mag_std=mag[seg].std() if n else np.nan,
                             enmo=enmo[seg].mean() if n else np.nan,
                             angle_z=np.degrees(np.arctan2(xyz[seg, 2], np.hypot(xyz[seg, 0], xyz[seg, 1]))).mean() if n else np.nan,
                             light=acti.light.to_numpy()[seg].mean() if n else np.nan,
                             temp=acti.temp.to_numpy()[seg].mean() if n else np.nan))
        print(tag, "acti %.1fh, offset to rec start %.0fs, epochs %d, covered %d" % (
            (t[-1]-t[0])/3600, t[0], len(s1), int((hi-lo > 2900).sum())), flush=True)
pd.DataFrame(rows).to_csv(out, index=False)
