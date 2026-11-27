import zipfile, io, os, glob, numpy as np, pandas as pd
from pathlib import Path
DATA = os.environ.get("DATA_ROOT", str(Path(__file__).resolve().parents[2] / "data"))
R = os.path.join(DATA, "realworld2016")
acts = ["climbingdown", "climbingup", "jumping", "lying", "running", "sitting", "standing", "walking"]
z = zipfile.ZipFile(f"{R}/proband1/data/acc_walking_csv.zip"); print(z.read("readMe").decode(errors="ignore")[:600])
# sensor별 sampling rate (proband1, walking, chest)
for s, pre in [("acc", "acc"), ("gyr", "Gyroscope"), ("mag", "MagneticField"), ("lig", "Light"), ("mic", "Microphone"), ("gps", "GPS")]:
    z = zipfile.ZipFile(f"{R}/proband1/data/{s}_walking_csv.zip")
    names = [n for n in z.namelist() if n.endswith(".csv")]
    f = [n for n in names if "chest" in n][0]
    df = pd.read_csv(io.BytesIO(z.read(f)))
    t = df["attr_time"].to_numpy()
    print(f"{s}: files={len(names)} positions={[n.split('_')[-1][:-4] for n in names]} cols={list(df.columns)[1:]} fs~{1000/np.median(np.diff(t)):.2f}Hz rows={len(df)}")
# activity별 시간 (forearm acc, 전 proband)
rows = []
for p in range(1, 16):
    for a in acts:
        fn = f"{R}/proband{p}/data/acc_{a}_csv.zip"
        z = zipfile.ZipFile(fn); names = [n for n in z.namelist() if n.endswith(".csv")]
        fa = [n for n in names if "forearm" in n]
        if not fa: rows.append(dict(p=p, act=a, min=np.nan, note="no forearm: " + ",".join(names[:2]))); continue
        t = pd.read_csv(io.BytesIO(z.read(fa[0])), usecols=["attr_time"]).attr_time.to_numpy()
        rows.append(dict(p=p, act=a, min=(t[-1] - t[0]) / 60000, note=f"{len(names)} files"))
df = pd.DataFrame(rows)
print(df.pivot(index="p", columns="act", values="min").round(1).to_string())
print("total hours (forearm acc) %.1f" % (df["min"].sum() / 60))
odd = df[df.note.str.contains("no forearm") | (df.note != "7 files")]
print(odd.to_string() if len(odd) else "all activity zips have 7 positions")
