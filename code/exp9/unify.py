"""원본 4종 → 통일 포맷 (32 Hz, g, 손목/forearm 3축 ACC + 세부 label).

  python unify.py                       # 4종 전부
  python unify.py bid eesm19 --jobs 6   # 일부만
  python unify.py --force               # 이미 만든 파일도 다시

결과: $DERIVED_ROOT/unified/<dataset>/<subject>__<rec>.npz, 요약은 unified/summary_<dataset>.csv
"""
import argparse, datetime as dt, glob, io, json, pickle, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, scipy.io as sio
from common import DATA_ROOT, UNIFIED, FS, DATASETS, RW_ACTS, resample, epoch_labels, save_rec

BID_ROOT = DATA_ROOT / "multinight_hr_acc" / "a-multi-night-instantaneous-heart-rate-and-accelerometry-dataset-with-eeg-sleep-stage-labels-1.0.1"
EESM_ROOT = DATA_ROOT / "eesm19"
WESAD_ROOT = DATA_ROOT / "wesad" / "WESAD"
RW_ROOT = DATA_ROOT / "realworld2016"


# ---------------- WESAD: wrist E4 ACC 32 Hz, 단위 1/64 g ----------------
WESAD_MAP = {0: 24, 1: 20, 2: 21, 3: 22, 4: 23}   # 5/6/7은 readme에서 무시하라고 함 → -1

def wesad_jobs():
    return [(s,) for s in sorted(p.name for p in WESAD_ROOT.glob("S*") if (p / f"{p.name}.pkl").exists())]

def wesad_one(subject):
    with open(WESAD_ROOT / subject / f"{subject}.pkl", "rb") as f:
        d = pickle.load(f, encoding="latin1")
    w = d["signal"]["wrist"]
    acc = w["ACC"].astype(np.float32) / 64.0
    lab = np.ravel(d["label"])
    idx = np.minimum(np.round(np.arange(len(acc)) * 700 / 32).astype(np.int64), len(lab) - 1)
    lut = np.full(256, -1, np.int16)
    for k, v in WESAD_MAP.items(): lut[k] = v
    fine = lut[lab[idx].astype(np.int64)]
    extras = {"bvp": (np.ravel(w["BVP"]).astype(np.float32), 64), "eda": (np.ravel(w["EDA"]).astype(np.float32), 4),
              "temp": (np.ravel(w["TEMP"]).astype(np.float32), 4)}
    del d
    return save_rec("wesad", subject, "session", acc, np.ones(len(acc), bool), fine, t0=0.0, extras=extras,
                    label_len_ratio=round(len(lab) / 700 / (len(acc) / 32), 4))


# ---------------- RealWorld: forearm phone ACC 50 Hz, m/s² ----------------
def realworld_jobs():
    return [(p.name, a) for p in sorted(RW_ROOT.glob("proband*"), key=lambda p: int(p.name[7:])) for a in RW_ACTS]

def _rw_forearm(z, act):
    """zip 안의 forearm csv. 중첩 zip(proband 4·7·14 climbing)은 part별로 돌려줌."""
    names = z.namelist()
    inner = sorted(n for n in names if n.endswith("_csv.zip"))
    if inner:
        for n in inner:
            part = n.split("_")[-2]
            yield from ((f"{act}_{part}", df) for _, df in _rw_forearm(zipfile.ZipFile(io.BytesIO(z.read(n))), act))
        return
    fa = [n for n in names if n.endswith("forearm.csv")]
    if fa:
        yield act, pd.read_csv(io.BytesIO(z.read(fa[0])))

def realworld_one(subject, act):
    z = zipfile.ZipFile(RW_ROOT / subject / "data" / f"acc_{act}_csv.zip")
    out = []
    for rec, df in _rw_forearm(z, act):
        t = df["attr_time"].to_numpy(np.float64) / 1000
        x = df[["attr_x", "attr_y", "attr_z"]].to_numpy(np.float64) / 9.81
        g, y, valid = resample(t, x, fs_in=50)
        fine = np.full(len(y), 10 + RW_ACTS.index(act), np.int16)
        out.append(save_rec("realworld", subject, rec, y, valid, fine, t0=float(g[0])))
    if not out:
        return dict(dataset="realworld", subject=subject, rec=act, n=0, note="forearm 없음")
    return out


# ---------------- BID: motion ~50 Hz g, labels.mat 30 s epoch, recStart = 미국 동부 시간 ----------------
BID_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}   # 5 = unknown → -1
ET = ZoneInfo("America/New_York")

def bid_jobs():
    return [(n.split("/")[-2], n.split("/")[-1]) for n in sorted(glob.glob(f"{BID_ROOT}/Bidslab*/[0-9]*"))]

def bid_one(subject, night):
    d = BID_ROOT / subject / night
    m = sio.loadmat(d / "labels.mat")
    rec_start = dt.datetime.strptime(str(np.ravel(m["recStart"])[0]), "%Y-%m-%d %H:%M:%S").replace(tzinfo=ET).timestamp()
    expert = np.ravel(m["expert_label"]).astype(np.int64)
    mo = pd.read_csv(d / "motion.csv")
    # label 구간 ±30분만 사용. motion.csv 뒤에 label 없는 다른 날 기록이 붙어 있는 밤이 있음 (예: Bidslab00/2, 15 h 뒤 8 h)
    n_raw = len(mo)
    mo = mo[(mo.Timestamp >= rec_start - 1800) & (mo.Timestamp < rec_start + 30 * len(expert) + 1800)]
    g, y, valid = resample(mo.Timestamp.to_numpy(), mo[["x", "y", "z"]].to_numpy(), fs_in=50)
    lut = np.full(16, -1, np.int16)
    for k, v in BID_MAP.items(): lut[k] = v
    fine = epoch_labels(g - rec_start, lut[expert])
    hr = pd.read_csv(d / "hr.csv", header=None).to_numpy(np.float64)
    x_hr = np.stack([hr[:, 0] - g[0], hr[:, 1]], 1).astype(np.float32)   # (초: acc 첫 sample 기준, bpm)
    return save_rec("bid", subject, night, y, valid, fine, t0=float(g[0]), extras={"hr": (x_hr, None)},
                    rec_start=rec_start, motion_start_minus_recstart_s=round(float(g[0] - rec_start), 1),
                    epochs=len(expert), dreem_len=int(np.ravel(m["dreem_label"]).size), motion_rows_dropped=n_raw - len(mo))


# ---------------- EESM19: GENEActiv 100 Hz g, PSG 30 s epoch (ses-001~004) ----------------
EESM_MAP = {1: 0, 2: 4, 3: 1, 4: 2, 5: 3}   # 1=W 2=REM 3=N1 4=N2 5=N3 (OpenNeuro ds005185 task-sleep_events.json), 6=A 7=Artefact 8=Unscored → -1

def eesm19_jobs():   # 받은 피험자 전부. PSG label은 ses-001~004에만 있음
    return [(p.name, ses) for p in sorted(EESM_ROOT.glob("sub-*")) for ses in [1, 2, 3, 4]
            if list((p / f"ses-{ses:03d}" / "beh").glob("*acq-acti_physio.tsv.gz"))
            and list((p / f"ses-{ses:03d}" / "eeg").glob("*acq-scoring1_events.tsv"))]

def _dn2dt(d):
    return dt.datetime.fromordinal(int(d)) + dt.timedelta(days=d % 1) - dt.timedelta(days=366)

def _hour_offset(sub, ses, start):
    """sessions.tsv 시작 시각과 diary 'Start of recording' 손글씨 시각의 정수 시간 차 (label 안 씀)."""
    p = EESM_ROOT / sub / f"ses-{ses:03d}/eeg/{sub}_ses-{ses:03d}_task-sleep_acq-diary_events.tsv"
    if not p.exists():
        return 0, "diary 없음"
    diary = pd.read_csv(p, sep="\t")
    row = diary.loc[diary.trial_type == "Start of recording", "writtenTime"]
    if row.empty or pd.isna(row.iloc[0]):
        return 0, "diary에 Start of recording 없음"
    w = float(row.iloc[0])
    hh = int(w); mm = int(round((w - hh) * 100))   # 22.4 → 22:40
    rec = _dn2dt(start)
    if not (0 <= hh < 24 and 0 <= mm < 60):
        return 0, f"diary 시각 해석 불가 ({w})"
    diff_h = ((rec - rec.replace(hour=hh, minute=mm)).total_seconds() / 3600 + 12) % 24 - 12
    return int(round(diff_h)), f"diary {hh:02d}:{mm:02d} vs sessions.tsv {rec:%H:%M}"

def eesm19_one(sub, ses):
    tag = f"{sub}_ses-{ses:03d}"
    st = pd.read_csv(EESM_ROOT / sub / f"{sub}_sessions.tsv", sep="\t")
    start = float(st.loc[st.sessionNumber == ses, "sessionsStartTime"].iloc[0])
    off_h, off_note = _hour_offset(sub, ses, start)
    a = pd.read_csv(EESM_ROOT / sub / f"ses-{ses:03d}/beh/{tag}_task-sleep_acq-acti_physio.tsv.gz", sep="\t", dtype=np.float64)
    acti_minus_session_h = round(float((a.iloc[0, 0] - start) * 24), 2)   # 시각 점검용 (HANDOFF 3절)
    t = (a.iloc[:, 0].to_numpy() - start) * 86400.0 + off_h * 3600.0   # 보정된 recording start 기준 초
    g, y, valid = resample(t, a[["xacc", "yacc", "zacc"]].to_numpy(), fs_in=100)
    s1 = pd.read_csv(EESM_ROOT / sub / f"ses-{ses:03d}/eeg/{tag}_task-sleep_acq-scoring1_events.tsv", sep="\t")
    lut = np.full(16, -1, np.int16)
    for k, v in EESM_MAP.items(): lut[k] = v
    fine = epoch_labels(g, lut[s1.iloc[:, 2].to_numpy(np.int64)], onsets=s1.onset.to_numpy())
    return save_rec("eesm19", sub, f"ses-{ses:03d}", y, valid, fine, t0=float(g[0]), offset_h=off_h, offset_note=off_note,
                    acti_minus_session_h=acti_minus_session_h, scorer="scoring1")


LOADERS = {"wesad": (wesad_jobs, wesad_one, 2),   # pkl 1개가 1 GB 가까이라 동시 2개까지
           "realworld": (realworld_jobs, realworld_one, 8),
           "bid": (bid_jobs, bid_one, 6),
           "eesm19": (eesm19_jobs, eesm19_one, 4)}

def _out_exists(ds, args):
    if ds == "realworld":   # rec 이름이 part로 나뉠 수 있어서 prefix로 확인
        return any((UNIFIED / ds).glob(f"{args[0]}__{args[1]}*.npz"))
    rec = "session" if ds == "wesad" else args[1] if ds == "bid" else f"ses-{args[1]:03d}"
    return (UNIFIED / ds / f"{args[0]}__{rec}.npz").exists()

def _run(ds, fn, args):
    try:
        r = fn(*args)
        return r if isinstance(r, list) else [r]
    except Exception as e:   # 한 recording이 실패해도 나머지는 계속
        return [dict(dataset=ds, subject=args[0], rec=str(args[1:]), n=0, note=f"ERROR {type(e).__name__}: {e}")]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=DATASETS)
    ap.add_argument("--jobs", type=int, default=0, help="동시 처리 수 (기본: 데이터셋별 권장값)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="데이터셋별 앞에서 N개만 (테스트용)")
    a = ap.parse_args()
    for ds in a.datasets:
        jobs_fn, fn, nj = LOADERS[ds]
        jobs = jobs_fn()
        if a.limit: jobs = jobs[:a.limit]
        todo = [j for j in jobs if a.force or not _out_exists(ds, j)]
        print(f"[{ds}] {len(jobs)}개 중 {len(todo)}개 처리 → {UNIFIED / ds}", flush=True)
        with ProcessPoolExecutor(a.jobs or nj) as ex:
            for i, res in enumerate(ex.map(_run, [ds] * len(todo), [fn] * len(todo), todo), 1):
                for r in res:
                    print(f"  [{i}/{len(todo)}] {r['subject']} {r['rec']} n={r.get('n')} {r.get('note', '')}", flush=True)
        summarize(ds)

def summarize(ds):
    from common import list_recs, load_rec, FINE
    rows = []
    for p in list_recs(ds):
        r = load_rec(p)
        v = r["valid"]; f = r["fine"]
        mag = np.linalg.norm(r["acc"][v], axis=1) if v.any() else np.array([np.nan])
        row = dict(subject=r["meta"]["subject"], rec=r["meta"]["rec"], hours=len(v) / FS / 3600,
                   valid_h=v.sum() / FS / 3600, labeled_h=(f >= 0).sum() / FS / 3600, mag_median=float(np.median(mag)))
        row.update({FINE[k]: (f == k).sum() / FS / 3600 for k in np.unique(f[f >= 0])})
        for k in ("motion_start_minus_recstart_s", "offset_h", "offset_note", "acti_minus_session_h", "label_len_ratio"):
            if k in r["meta"]: row[k] = r["meta"][k]
        rows.append(row)
    df = pd.DataFrame(rows).fillna(0)
    df.to_csv(UNIFIED / f"summary_{ds}.csv", index=False)
    lab_cols = [c for c in df.columns if c not in ("subject", "rec", "hours", "valid_h", "labeled_h", "mag_median",
                                                    "motion_start_minus_recstart_s", "offset_h", "offset_note",
                                                    "acti_minus_session_h", "label_len_ratio")]
    print(f"[{ds}] recordings {len(df)}, subjects {df.subject.nunique()}, 총 {df.hours.sum():.1f} h, "
          f"valid {df.valid_h.sum():.1f} h, labeled {df.labeled_h.sum():.1f} h, |acc| median {df.mag_median.median():.3f} g")
    print("   label별 시간(h): " + ", ".join(f"{c} {df[c].sum():.1f}" for c in lab_cols), flush=True)

if __name__ == "__main__":
    sys.exit(main())
