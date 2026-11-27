"""EESM19 actigraphy -> 30s epoch features (+ context), 시간 정렬 보정 포함.

정렬 보정: sessions.tsv의 시작 시각과 diary의 'Start of recording' 손글씨 시각을 비교해
정수 시간(clock/timezone) 오차만 보정한다. label은 쓰지 않는다.
"""
import numpy as np, pandas as pd, datetime as dt
from pathlib import Path
from scipy.signal import welch
import os
UP = REPO = Path(os.environ.get("EESM19_ROOT", Path(__file__).resolve().parents[3] / "data" / "eesm19"))  # 프로젝트 루트/data/eesm19
FS = 100

def dn2dt(d): return dt.datetime.fromordinal(int(d)) + dt.timedelta(days=d % 1) - dt.timedelta(days=366)

def hour_offset(sub, ses, start):
    diary = pd.read_csv(REPO/sub/f"ses-{ses:03d}/eeg/{sub}_ses-{ses:03d}_task-sleep_acq-diary_events.tsv", sep="\t")
    w = float(diary.loc[diary.trial_type == "Start of recording", "writtenTime"].iloc[0])
    hh = int(w); mm = int(round((w - hh) * 100)); w = f"{hh:02d}:{mm:02d}"  # 22.4 -> 22:40
    rec = dn2dt(start); written = rec.replace(hour=hh, minute=mm)
    diff_h = ((rec - written).total_seconds() / 3600 + 12) % 24 - 12
    return int(round(diff_h)), rec, w

def epoch_feats(t, xyz, light, temp, onsets):
    mag = np.linalg.norm(xyz, axis=1)
    lo = np.searchsorted(t, onsets); hi = np.searchsorted(t, onsets + 30)
    # 5s 평균 arm angle (van Hees) 및 그 변화량
    ang = np.degrees(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))
    F = []
    for a, b in zip(lo, hi):
        if b - a < 0.9 * 30 * FS: F.append(None); continue
        m, v, g = mag[a:b], xyz[a:b], ang[a:b]
        n5 = (len(g) // 500) * 500
        a5 = g[:n5].reshape(-1, 500).mean(1)
        dm = np.abs(np.diff(m))
        f, p = welch(m - m.mean(), fs=FS, nperseg=512)
        tot = p.sum() + 1e-12
        F.append(dict(
            mag_mean=m.mean(), mag_std=m.std(), mag_p95=np.percentile(m, 95), mag_p5=np.percentile(m, 5),
            mag_range=m.max() - m.min(), enmo=np.maximum(m - 1, 0).mean(),
            x_std=v[:, 0].std(), y_std=v[:, 1].std(), z_std=v[:, 2].std(),
            jerk_mean=dm.mean(), jerk_max=dm.max(), active_frac=(dm > 0.01).mean(),
            ang_mean=g.mean(), ang_std=g.std(), ang_change=np.abs(np.diff(a5)).sum(),
            band_0_1=p[f < 1].sum() / tot, band_1_3=p[(f >= 1) & (f < 3)].sum() / tot, band_3_10=p[(f >= 3) & (f < 10)].sum() / tot,
            light=light[a:b].mean(), temp=temp[a:b].mean()))
    return F

rows = []
for sub in ["sub-019", "sub-020"]:
    st = pd.read_csv(UP/sub/f"{sub}_sessions.tsv", sep="\t")
    for ses in [1, 2, 3, 4]:
        tag = f"{sub}_ses-{ses:03d}"
        start = float(st.loc[st.sessionNumber == ses, "sessionsStartTime"].iloc[0])
        off_h, rec, w = hour_offset(sub, ses, start)
        d = np.load(f"cache/{tag}.npz")
        t = d["t"] + off_h * 3600.0   # 보정된 recording start 기준 초
        print(f"{tag}: sessions.tsv {rec:%H:%M}, diary {w} -> offset {off_h:+d} h", flush=True)
        F = epoch_feats(t, d["xyz"], d["light"], d["temp"], d["onset"])
        y2 = dict(zip(np.round(d["onset2"], 1), d["y2"]))
        n = len(d["onset"])
        for i, (on, y, f) in enumerate(zip(d["onset"], d["y1"], F)):
            if f is None: continue
            rows.append(dict(sub=sub, ses=ses, epoch=i, onset=on, rel_pos=i / n, hours=on / 3600,
                             y1=int(y), y2=y2.get(round(on, 1), np.nan), offset_h=off_h, **f))
df = pd.DataFrame(rows)

# night 단위 정규화 + context feature
base = ["mag_std", "enmo", "jerk_mean", "jerk_max", "active_frac", "ang_change", "ang_std", "mag_range"]
df["temp_rel"] = df.temp - df.groupby(["sub", "ses"]).temp.transform("median")
df["light_log"] = np.log1p(df.light)
for c in base:
    df[c] = np.log(df[c] + 1e-4) if c not in ("active_frac",) else df[c]
    g = df.groupby(["sub", "ses"])[c]
    df[c + "_z"] = (df[c] - g.transform("median")) / (g.transform(lambda s: s.quantile(.75) - s.quantile(.25)) + 1e-6)
    for k in [5, 11, 21, 41]:   # 2.5 / 5.5 / 10.5 / 20.5 분 centered window
        df[f"{c}_m{k}"] = g.transform(lambda s: s.rolling(k, center=True, min_periods=1).mean())
        df[f"{c}_x{k}"] = g.transform(lambda s: s.rolling(k, center=True, min_periods=1).max())
    df[c + "_d1"] = g.diff().fillna(0)
# 직전/직후 '큰 움직임'까지의 거리 (분)
thr = np.log(0.02 + 1e-4)
def dist_to_move(s, rev=False):
    v = s.to_numpy()[::-1] if rev else s.to_numpy(); out = np.zeros(len(v)); last = -1e3
    for i, x in enumerate(v):
        if x > thr: last = i
        out[i] = min(i - last, 120) * 0.5
    return pd.Series(out[::-1] if rev else out, index=s.index)
g = df.groupby(["sub", "ses"]).mag_std
df["min_since_move"] = g.transform(dist_to_move)
df["min_until_move"] = g.transform(lambda s: dist_to_move(s, rev=True))
df["temp_slope"] = df.groupby(["sub", "ses"]).temp.transform(lambda s: s.rolling(21, center=True, min_periods=2).apply(lambda w: np.polyfit(np.arange(len(w)), w, 1)[0], raw=True))
df.to_pickle("epoch_features.pkl")
print(df.shape, "features:", df.shape[1] - 10)
print(df.groupby(["sub", "ses"]).size().to_string())
