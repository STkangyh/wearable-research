import pickle, numpy as np, glob, os, json
from pathlib import Path
DATA = os.environ.get("DATA_ROOT", str(Path(__file__).resolve().parents[2] / "data"))
root = os.path.join(DATA, "wesad/WESAD")
out = {}
for p in sorted(glob.glob(f"{root}/S*/S*.pkl"), key=lambda s: int(os.path.basename(s)[1:-4])):
    d = pickle.load(open(p, "rb"), encoding="latin1")
    l = np.asarray(d["label"]); u, c = np.unique(l, return_counts=True)
    out[d["subject"]] = dict(total_min=round(len(l) / 700 / 60, 1), **{f"L{int(k)}": round(v / 700 / 60, 1) for k, v in zip(u, c)})
    print(d["subject"], out[d["subject"]], flush=True)
json.dump(out, open("wesad_summary.json", "w"), indent=1)
