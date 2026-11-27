"""EESM19 sub-019: 16박 요약 (diary, 설문, PSG scoring, actigraphy)."""
import numpy as np, pandas as pd, datetime as dt, json, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
SUB = "sub-019"; root = os.environ.get("EESM19_ROOT", str(HERE.parents[1] / "data" / "eesm19"))
def dn2dt(d): return dt.datetime.fromordinal(int(d)) + dt.timedelta(days=d % 1) - dt.timedelta(days=366)
STAGE = {1: "W", 2: "REM", 3: "N1", 4: "N2", 5: "N3", 7: "art"}  # 추정 매핑
ses_tab = pd.read_csv(f"{root}/{SUB}/{SUB}_sessions.tsv", sep="\t")
OFFSET_H = {2: 1}  # sessions.tsv 1h 오차 (diary 기준 보정)
rows, hyp = [], {}
for _, r in ses_tab.iterrows():
    s = int(r.sessionNumber); tag = f"{SUB}_ses-{s:03d}"; d = f"{root}/{SUB}/ses-{s:03d}"
    start = float(r.sessionsStartTime) - OFFSET_H.get(s, 0) / 24
    st = dn2dt(start)
    diary = pd.read_csv(f"{d}/eeg/{tag}_task-sleep_acq-diary_events.tsv", sep="\t")
    on = dict(zip(diary.trial_type, diary.onset))
    q = pd.read_csv(f"{d}/beh/{tag}_task-comfort_acq-questionnaire_beh.tsv", sep="\t").iloc[0].to_dict()
    lo, up = on.get("Lights Out"), on.get("Got up")
    row = dict(ses=s, part="a(PSG)" if s <= 4 else "b", date=(st - dt.timedelta(hours=12)).date().isoformat(),
               rec_start=st.strftime("%H:%M"), lights_out_s=lo, got_up_s=up,
               sleepQuality=q.get("sleepQuality"), relativeSleepQuality=q.get("relativeSleepQuality"),
               earEEGInfluence=q.get("earEEGInfluence"), comfort=q.get("overallComfort"))
    # actigraphy: 30s 움직임
    a = pd.read_csv(f"{d}/beh/{tag}_task-sleep_acq-acti_physio.tsv.gz", sep="\t")
    t = (a.iloc[:, 0].to_numpy() - start) * 86400
    mag = np.linalg.norm(a[["xacc", "yacc", "zacc"]].to_numpy(float), axis=1)
    b = (t // 30).astype(int); sd = pd.Series(mag).groupby(b).std()
    if lo is not None and up is not None and not np.isnan(lo) and not np.isnan(up) and up > lo:
        w = sd[(sd.index * 30 >= lo) & (sd.index * 30 < up)]
        row.update(tib_h=(up - lo) / 3600, acti_still_pct=100 * (w < 0.02).mean(), acti_move_epochs=int((w >= 0.02).sum()))
    if s <= 4:
        sc = pd.read_csv(f"{d}/eeg/{tag}_task-sleep_acq-scoring1_events.tsv", sep="\t")
        y = sc.iloc[:, 2].map(STAGE).to_numpy(); o = sc.onset.to_numpy()
        hyp[s] = dict(onset=o.tolist(), stage=y.tolist())
        sleep = np.isin(y, ["N1", "N2", "N3", "REM"])
        L = lo if lo is not None and not np.isnan(lo) else o[0]
        U = up if up is not None and not np.isnan(up) else o[-1] + 30
        m = (o >= L) & (o < U)
        ys, ss = y[m], sleep[m]
        first = np.argmax(ss); last = len(ss) - 1 - np.argmax(ss[::-1])
        rem_idx = np.where(ys == "REM")[0]
        row.update(psg_tib_h=m.sum() / 120, tst_h=ss.sum() / 120, se_pct=100 * ss.mean(),
                   sol_min=first * 0.5, waso_min=((~ss[first:last + 1]) & (ys[first:last + 1] == "W")).sum() * 0.5,
                   rem_lat_min=(rem_idx[0] - first) * 0.5 if len(rem_idx) else np.nan,
                   **{f"{k}_pct": 100 * (ys[ss] == k).mean() for k in ["N1", "N2", "N3", "REM"]},
                   art_epochs=int((ys == "art").sum()))
        s2 = pd.read_csv(f"{d}/eeg/{tag}_task-sleep_acq-scoring2_events.tsv", sep="\t")
        y2 = dict(zip(np.round(s2.onset, 1), s2.iloc[:, 2]))
        a1 = sc.iloc[:, 2].to_numpy(); a2 = np.array([y2.get(round(x, 1), -1) for x in o])
        k = (a1 != 7) & (a2 != 7) & (a2 != -1); row["scorer_agree_pct"] = 100 * (a1[k] == a2[k]).mean()
    rows.append(row)
df = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(df.round(1).to_string(index=False))
df.to_csv(HERE / "sub019_nights.csv", index=False)
json.dump(hyp, open(HERE / "sub019_hypnograms.json", "w"))
