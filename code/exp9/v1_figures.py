"""v1(12-06 최종 R3) 보고서용 figure 4개. 새로 학습하지 않고 Astrago에 저장된 test 예측만 다시 읽습니다.

  fig1_timeline.png          합성 하루 1개: 정답, R3 예측, P(sleep)
  fig2_error_breakdown.png   최종 test 오류 8,451개의 종류별 분해
  fig3_bid_subjects.png      BID test subject 9명의 wake / sleep recall
  fig4_bid_wake_timing.png   밤 시작 후 경과 시간과 W 종류별 BID wake recall

입력은 check_v1.py와 같습니다 (FOLLOWUP_ROOT, DERIVED_ROOT).

  python v1_figures.py [--boot 1000] [--out v1_figures]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from check_v1 import DERIVED, RES, SLEEP, STILL, MOVING

WIN = 10 / 3600  # window 길이 (h)
COL = {SLEEP: "#257de0", STILL: "#f47230", MOVING: "#00b894", -1: "#e7e7e7"}
NAME = {SLEEP: "Sleep", STILL: "Still", MOVING: "Moving", -1: "No label"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load():
    d = np.load(RES / "10_R3_test_predictions.npz")
    days = json.loads((DERIVED / "synth" / "days_test.json").read_text())
    y, p, P, ds, day = d["y"], d["prediction"], d["P"], d["dataset"], d["day"]
    pos = np.zeros(len(day), int)  # 하루 안 window 번호 (window j는 j*320 sample에서 시작)
    for i in np.unique(day):
        m = day == i
        pos[m] = np.arange(m.sum())
    night = np.array([days[i]["night"] for i in day], dtype=object)
    subj = np.array([n.split("/")[1] for n in night], dtype=object)
    return dict(y=y, p=p, P=P, ds=ds, day=day, pos=pos, night=night, subj=subj, days=days)


def subject_labels(D):
    """BID subject ID → 익명 번호. wake recall이 높은 순서로 Subject 1, 2, ... (figure C와 같은 순서)"""
    m = (D["ds"] == 2) & (D["y"] >= 0) & (D["y"] != SLEEP)
    subj, hit = D["subj"][m], D["p"][m] != SLEEP
    order = sorted(np.unique(subj), key=lambda s: -hit[subj == s].mean())
    return {s: f"Subject {i + 1}" for i, s in enumerate(order)}


def runs(a):
    """같은 값이 이어지는 구간 [(start, length, value)]"""
    cut = np.flatnonzero(np.diff(a)) + 1
    st = np.r_[0, cut]
    ln = np.diff(np.r_[st, len(a)])
    return list(zip(st, ln, a[st]))


def bid_night_table(D):
    """BID valid window마다 밤 시작 후 시간(h)과 W 종류(sleep onset 전 / WASO / 마지막 기상 후)."""
    m = (D["ds"] == 2) & (D["y"] >= 0)
    idx = np.flatnonzero(m)
    hrs = np.zeros(len(idx))
    kind = np.full(len(idx), "", dtype=object)
    for n in np.unique(D["night"][idx]):
        k = D["night"][idx] == n
        ii = idx[k]
        t = (D["pos"][ii] - D["pos"][ii].min()) * WIN
        hrs[k] = t
        sl = np.flatnonzero(D["y"][ii] == SLEEP)
        j = np.arange(len(ii))
        kk = np.where(j < sl[0], "Before sleep onset", np.where(j > sl[-1], "After final awakening", "WASO"))
        kind[k] = kk
    return idx, hrs, kind


def boot_groups(groups, stat, n_boot, rng):
    """groups: subject별 index 배열. subject를 복원추출해 stat의 95% CI."""
    keys = list(groups)
    out = []
    for _ in range(n_boot):
        ix = np.concatenate([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        out.append(stat(ix))
    return np.nanpercentile(out, [2.5, 97.5])


# ---------------------------------------------------------------- fig 1
def fig1(D, out):
    y, p, ds, day = D["y"], D["p"], D["ds"], D["day"]
    # BID W가 100 window 이상인 날 중 wake recall이 전체(0.539)에 가장 가까운 날
    best, gap = None, 9
    for i in np.unique(day):
        m = (day == i) & (ds == 2) & (y >= 0) & (y != SLEEP)
        if m.sum() < 100:
            continue
        r = np.mean(p[m] != SLEEP)
        if abs(r - 0.539) < gap:
            best, gap, rec = i, abs(r - 0.539), r
    m = day == best
    yy, pp, PP, dd = y[m], p[m], D["P"][m, SLEEP], ds[m]
    t = np.arange(m.sum()) * WIN
    night0 = t[dd == 2][0]
    dinfo = D["days"][best]

    fig, ax = plt.subplots(3, 1, figsize=(9, 3.6), sharex=True,
                           gridspec_kw=dict(height_ratios=[1, 1, 2.2], hspace=0.25))
    for a, lab, title in [(ax[0], yy, "Ground truth"), (ax[1], pp, "R3 prediction")]:
        for s, ln, v in runs(lab):
            a.broken_barh([(t[s], ln * WIN)], (0, 1), color=COL[int(v)], linewidth=0)
        a.set_ylim(0, 1)
        a.set_yticks([])
        a.set_ylabel(title, rotation=0, ha="right", va="center", color=INK)
        a.spines["left"].set_visible(False)
    ax[2].plot(t, PP, color=COL[SLEEP], lw=1)
    ax[2].axhline(0.5, color=INK2, lw=0.8, ls="--")
    ax[2].set_ylim(-0.02, 1.02)
    ax[2].set_ylabel("P(sleep)", rotation=0, ha="right", va="center", color=INK)
    ax[2].grid(axis="y", color=GRID, lw=0.6)
    ax[2].set_xlabel("Hours from start of synthetic day")
    for a in ax:
        a.axvline(night0, color=INK2, lw=0.8)
    tr = ax[0].get_xaxis_transform()
    ax[0].text(night0 / 2, 1.12, "Daytime: RealWorld + WESAD", ha="center", color=INK2, transform=tr)
    ax[0].text((night0 + t[-1]) / 2, 1.12, f"Night: BID ({subject_labels(D)[dinfo['night'].split('/')[1]]}, night {dinfo['night'].split('/')[2]})",
               ha="center", color=INK2, transform=tr)
    ax[0].set_xlim(0, t[-1] + WIN)
    hand = [Patch(color=COL[k], label=NAME[k]) for k in (SLEEP, STILL, MOVING, -1)]
    ax[2].legend(handles=hand, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.45))
    sw = np.sum(pp[1:] != pp[:-1]) / (len(pp) * WIN)
    fig.suptitle(f"Figure A. One test synthetic day ({dinfo['id']}): BID wake recall {rec:.2f}, "
                 f"{sw:.1f} predicted transitions/h", x=0.02, y=1.06, ha="left", fontsize=10, fontweight="bold",
                 color=INK)
    fig.savefig(out / "fig1_timeline.png")
    plt.close(fig)
    return dict(day=dinfo["id"], night=dinfo["night"], wake_recall=round(rec, 3), switches_per_h=round(sw, 2))


# ---------------------------------------------------------------- fig 2
def fig2(D, out):
    m = D["y"] >= 0
    y, p, ds = D["y"][m], D["p"][m], D["ds"][m]
    e = y != p
    cats = [
        ("BID: W → Sleep", e & (ds == 2) & (y != SLEEP) & (p == SLEEP), True),
        ("BID: Sleep → Still", e & (ds == 2) & (y == SLEEP) & (p == STILL), True),
        ("BID: Sleep → Moving", e & (ds == 2) & (y == SLEEP) & (p == MOVING), True),
        ("BID: W → Moving", e & (ds == 2) & (y == STILL) & (p == MOVING), False),
        ("RealWorld: Moving → Still", e & (ds == 0) & (y == MOVING) & (p == STILL), False),
        ("RealWorld: other", e & (ds == 0) & ~((y == MOVING) & (p == STILL)), False),
        ("WESAD: all", e & (ds == 1), False),
    ]
    n = np.array([c[1].sum() for c in cats])
    assert n.sum() == e.sum(), (n.sum(), e.sum())
    fig, ax = plt.subplots(figsize=(7, 3.2))
    yy = np.arange(len(cats))[::-1]
    for yi, (lab, _, hi), k in zip(yy, cats, n):
        ax.barh(yi, k, height=0.6, color=COL[SLEEP] if hi else "#9c9c9c")
        ax.text(k + e.sum() * 0.01, yi, f"{k:,} ({k / e.sum():.1%})", va="center", color=INK)
    ax.set_yticks(yy, [c[0] for c in cats], color=INK)
    ax.set_xlim(0, n.max() * 1.3)
    ax.set_xlabel("Misclassified windows")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    share = n[:3].sum() / e.sum()
    ax.set_title(f"Figure B. Final R3 test errors ({e.sum():,} of {m.sum():,} windows): "
                 f"BID sleep↔wake = {share:.1%}")
    fig.savefig(out / "fig2_error_breakdown.png")
    plt.close(fig)
    return {c[0]: int(k) for c, k in zip(cats, n)} | {"bid_sleep_wake_share": round(share, 4)}


# ---------------------------------------------------------------- fig 3
def fig3(D, out, n_boot, rng):
    m = (D["ds"] == 2) & (D["y"] >= 0)
    y, p, subj, night = D["y"][m], D["p"][m], D["subj"][m], D["night"][m]
    wake_y, wake_p = y != SLEEP, p != SLEEP
    rows = []
    for s in np.unique(subj):
        k = subj == s
        nights = {n: np.flatnonzero(k & (night == n)) for n in np.unique(night[k])}
        wr = lambda ix: np.mean(wake_p[ix][wake_y[ix]]) if wake_y[ix].any() else np.nan
        sr = lambda ix: np.mean(~wake_p[ix][~wake_y[ix]])
        ix = np.flatnonzero(k)
        rows.append(dict(subj=s, n_nights=len(nights), n_wake=int(wake_y[ix].sum()),
                         wake=wr(ix), wake_ci=boot_groups(nights, wr, n_boot, rng),
                         sleep=sr(ix), sleep_ci=boot_groups(nights, sr, n_boot, rng)))
    rows.sort(key=lambda r: r["wake"])
    allw = np.mean(wake_p[wake_y])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.axvline(allw, color=INK2, lw=0.8, ls="--")
    ax.text(allw, len(rows) - 0.4, f" pooled wake recall {allw:.3f}", color=INK2, va="bottom")
    for i, r in enumerate(rows):
        for key, c, dy in [("wake", COL[STILL], 0.12), ("sleep", COL[SLEEP], -0.12)]:
            lo, hi = r[f"{key}_ci"]
            ax.plot([lo, hi], [i + dy] * 2, color=c, lw=2, solid_capstyle="round")
            ax.plot(r[key], i + dy, "o", color=c, ms=6, mec="white", mew=1)
        ax.text(1.03, i, f"{r['n_nights']} nights, {r['n_wake']:,} W", va="center", color=INK2,
                transform=ax.get_yaxis_transform())
    # 원래 ID 대신 wake recall 순위로 익명 번호 (위에서부터 Subject 1). 대응표는 콘솔에만 출력
    lab = subject_labels(D)
    for r in rows:
        r["label"] = lab[r["subj"]]
    ax.set_yticks(range(len(rows)), [r["label"] for r in rows], color=INK)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel("Recall (dot: subject; bar: 95% CI from resampling the subject's nights)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(handles=[plt.Line2D([], [], color=COL[STILL], marker="o", lw=2, label="Wake recall (W → not Sleep)"),
                       plt.Line2D([], [], color=COL[SLEEP], marker="o", lw=2, label="Sleep recall")],
              loc="lower center", bbox_to_anchor=(0.45, -0.3), ncol=2)
    ax.set_title("Figure C. BID test subjects (n = 9, ordered by wake recall): wake and sleep recall of the final R3")
    fig.savefig(out / "fig3_bid_subjects.png")
    plt.close(fig)
    return [dict(label=r["label"], subj=r["subj"], nights=r["n_nights"], n_wake=r["n_wake"], wake=round(r["wake"], 3),
                 sleep=round(r["sleep"], 3)) for r in rows]


# ---------------------------------------------------------------- fig 4
def fig4(D, out, n_boot, rng):
    idx, hrs, kind = bid_night_table(D)
    y, p, subj = D["y"][idx], D["p"][idx], D["subj"][idx]
    w = y != SLEEP
    hit = p != SLEEP
    groups = {s: np.flatnonzero(subj == s) for s in np.unique(subj)}
    rec = lambda sel: (lambda ix: np.mean(hit[ix][sel[ix]]) if sel[ix].any() else np.nan)

    hb = hrs.astype(int)
    hours = np.arange(hb.max() + 1)
    lab_h = [f"{h}–{h + 1}" for h in hours]
    r_h, ci_h, n_h = [], [], []
    for h in hours:
        sel = w & (hb == h)
        r_h.append(np.mean(hit[sel]) if sel.any() else np.nan)
        ci_h.append(boot_groups(groups, rec(sel), n_boot, rng))
        n_h.append(int(sel.sum()))
    kinds = ["Before sleep onset", "WASO", "After final awakening"]
    r_k, ci_k, n_k = [], [], []
    for k in kinds:
        sel = w & (kind == k)
        r_k.append(np.mean(hit[sel]))
        ci_k.append(boot_groups(groups, rec(sel), n_boot, rng))
        n_k.append(int(sel.sum()))

    fig = plt.figure(figsize=(9, 4.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1], height_ratios=[2, 1], hspace=0.15, wspace=0.35)
    a1 = fig.add_subplot(gs[0, 0])
    a2 = fig.add_subplot(gs[1, 0], sharex=a1)
    a3 = fig.add_subplot(gs[:, 1])
    ci_h = np.array(ci_h)
    a1.fill_between(hours, ci_h[:, 0], ci_h[:, 1], color=COL[STILL], alpha=0.18, lw=0)
    a1.plot(hours, r_h, "-o", color=COL[STILL], lw=2, ms=5, mec="white", mew=1)
    a1.set_ylim(0, 1)
    a1.set_ylabel("Wake recall")
    a1.grid(axis="y", color=GRID, lw=0.6)
    a1.set_title("(a) W recall by hour since the night's first labeled epoch")
    plt.setp(a1.get_xticklabels(), visible=False)
    a2.bar(hours, n_h, width=0.6, color="#9c9c9c")
    a2.set_ylabel("W windows")
    a2.set_xticks(hours, lab_h)
    a2.set_xlabel("Hours since first labeled epoch")
    a2.grid(axis="y", color=GRID, lw=0.6)
    a2.set_axisbelow(True)
    ci_k = np.array(ci_k)
    xk = np.arange(len(kinds))
    a3.bar(xk, r_k, width=0.6, color=COL[STILL])
    a3.errorbar(xk, r_k, yerr=[np.array(r_k) - ci_k[:, 0], ci_k[:, 1] - np.array(r_k)],
                fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for x, r, n, hi in zip(xk, r_k, n_k, ci_k[:, 1]):
        a3.text(x, hi + 0.02, f"{r:.2f}\nn={n:,}", ha="center", va="bottom", color=INK, fontsize=8)
    a3.set_xticks(xk, ["Before\nsleep onset", "WASO", "After final\nawakening"])
    a3.set_ylim(0, 1.15)
    a3.set_yticks(np.arange(0, 1.01, 0.2))
    a3.set_ylabel("Wake recall")
    a3.grid(axis="y", color=GRID, lw=0.6)
    a3.set_axisbelow(True)
    a3.set_title("(b) W recall by type")
    fig.suptitle("Figure D. When does the final R3 miss BID wake? (shaded / bars: 95% CI, subject bootstrap)",
                 x=0.06, ha="left", fontsize=10, fontweight="bold", color=INK, y=1.0)
    fig.savefig(out / "fig4_bid_wake_timing.png")
    plt.close(fig)
    return dict(by_hour={l: (round(r, 3), n) for l, r, n in zip(lab_h, r_h, n_h)},
                by_type={k: (round(r, 3), n, [round(c, 3) for c in ci]) for k, r, n, ci in zip(kinds, r_k, n_k, ci_k)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "v1_figures"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    D = load()
    print("[fig1]", fig1(D, out))
    print("[fig2]", fig2(D, out))
    for r in fig3(D, out, a.boot, rng):
        print("[fig3]", r)
    r4 = fig4(D, out, a.boot, rng)
    for k, v in r4["by_hour"].items():
        print("[fig4 hour]", k, v)
    for k, v in r4["by_type"].items():
        print("[fig4 type]", k, v)


if __name__ == "__main__":
    main()
