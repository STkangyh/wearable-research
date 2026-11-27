"""actigraphy + scoring을 session별 npz로 변환 (recording start 기준 초)."""
import numpy as np, pandas as pd
from pathlib import Path
import os
UP = REPO = Path(os.environ.get("EESM19_ROOT", Path(__file__).resolve().parents[3] / "data" / "eesm19"))  # 프로젝트 루트/data/eesm19
out = Path("cache"); out.mkdir(exist_ok=True)
for sub in ["sub-019", "sub-020"]:
    st = pd.read_csv(UP/sub/f"{sub}_sessions.tsv", sep="\t")
    for ses in [1, 2, 3, 4]:
        tag = f"{sub}_ses-{ses:03d}"
        start = float(st.loc[st.sessionNumber == ses, "sessionsStartTime"].iloc[0])
        a = pd.read_csv(UP/sub/f"ses-{ses:03d}/beh/{tag}_task-sleep_acq-acti_physio.tsv.gz", sep="\t", dtype=np.float64)
        t = (a.iloc[:, 0].to_numpy() - start) * 86400.0
        s1 = pd.read_csv(REPO/sub/f"ses-{ses:03d}/eeg/{tag}_task-sleep_acq-scoring1_events.tsv", sep="\t")
        s2 = pd.read_csv(REPO/sub/f"ses-{ses:03d}/eeg/{tag}_task-sleep_acq-scoring2_events.tsv", sep="\t")
        np.savez_compressed(out/f"{tag}.npz", t=t, xyz=a[["xacc","yacc","zacc"]].to_numpy(np.float32),
                            light=a.light.to_numpy(np.float32), temp=a.temp.to_numpy(np.float32),
                            onset=s1.onset.to_numpy(), y1=s1.iloc[:, 2].to_numpy(), onset2=s2.onset.to_numpy(), y2=s2.iloc[:, 2].to_numpy())
        print(tag, len(t), "dt=%.4f" % np.median(np.diff(t)), "scoring onsets equal:", np.allclose(s1.onset, s2.onset) if len(s1)==len(s2) else (len(s1), len(s2)), flush=True)
