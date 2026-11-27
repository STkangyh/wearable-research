import glob, os, numpy as np
from pathlib import Path
DATA = os.environ.get("DATA_ROOT", str(Path(__file__).resolve().parents[2] / "data"))
D = os.path.join(DATA, "mimic_bp/npy")
pid = "p000188"
for w in ["abp", "ecg", "ppg", "resp", "labels"]:
    a = np.load(f"{D}/{pid}_{w}.npy"); print(w, a.shape, a.dtype, "nan%%=%.1f" % (100 * np.isnan(a).mean()) if a.dtype.kind == "f" else "")
L = np.stack([np.load(p) for p in sorted(glob.glob(f"{D}/*_labels.npy"))])
print("patients", L.shape[0], "segments", L.shape[0] * L.shape[1], "hours %.0f" % (L.shape[0] * 30 * 30 / 3600))
s, d = L[..., 0].ravel(), L[..., 1].ravel()
print("SBP mean %.1f sd %.1f [%.0f, %.0f]; DBP mean %.1f sd %.1f [%.0f, %.0f]" % (s.mean(), s.std(), s.min(), s.max(), d.mean(), d.std(), d.min(), d.max()))
import ast
for sp in ["train", "val", "test"]:
    print(sp, len(ast.literal_eval(open(os.path.join(DATA, f"mimic_bp/{sp}_subjects.txt")).read())))
