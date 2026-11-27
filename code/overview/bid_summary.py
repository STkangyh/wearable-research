import glob, os, numpy as np, pandas as pd, scipy.io as sio, collections, json
from pathlib import Path
DATA = os.environ.get("DATA_ROOT", str(Path(__file__).resolve().parents[2] / "data"))
B = os.path.join(DATA, "multinight_hr_acc/a-multi-night-instantaneous-heart-rate-and-accelerometry-dataset-with-eeg-sleep-stage-labels-1.0.1")
m = sio.loadmat(f"{B}/Bidslab00/1/labels.mat"); print({k: (type(v), getattr(v, "shape", None)) for k, v in m.items() if not k.startswith("__")}); print("recStart", m["recStart"])
cnt_e, cnt_d = collections.Counter(), collections.Counter(); rows = []
for n in sorted(glob.glob(f"{B}/Bidslab*/[0-9]*")):
    m = sio.loadmat(f"{n}/labels.mat")
    e = np.ravel(m["expert_label"]).astype(int); d = np.ravel(m["dreem_label"]).astype(int)
    cnt_e.update(e.tolist()); cnt_d.update(d.tolist())
    k = min(len(e), len(d)); ee, dd = e[:k], d[:k]; ok = (ee != 5) & (dd != 5)
    rows.append(dict(night=n.split("/")[-2] + "/" + n.split("/")[-1], epochs=len(e), dreem_len=len(d), agree=(ee[ok] == dd[ok]).mean() if ok.any() else np.nan))
df = pd.DataFrame(rows)
print("nights", len(df), "subjects", df.night.str.split("/").str[0].nunique(), "hours %.0f" % (df.epochs.sum() * 30 / 3600), "epochs/night median", df.epochs.median())
print("expert label counts", dict(sorted(cnt_e.items())), "dreem", dict(sorted(cnt_d.items())))
print("dreem vs expert agreement mean %.3f (prefix-aligned)" % df.agree.mean(), "| nights with length mismatch:", int((df.epochs != df.dreem_len).sum()))
# sampling check on one night
mo = pd.read_csv(f"{B}/Bidslab00/1/motion.csv"); hr = pd.read_csv(f"{B}/Bidslab00/1/hr.csv", header=None)
print("motion fs ~%.1f Hz, dur %.1f h; hr median dt %.1f s, range %s" % (1 / np.median(np.diff(mo.Timestamp)), (mo.Timestamp.iloc[-1] - mo.Timestamp.iloc[0]) / 3600, np.median(np.diff(hr[0])), (hr[1].min(), hr[1].max())))
print("motion |acc| median %.3f g" % np.median(np.linalg.norm(mo[["x", "y", "z"]].to_numpy(), axis=1)))
