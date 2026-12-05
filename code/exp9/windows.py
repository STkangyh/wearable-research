"""합성 하루 → 10 s window 배열 (router 학습용) + 통계 + 하루 그림.

  python windows.py                     # 모든 split의 window 파일 + 통계
  python windows.py --split test --plot test_000

결과: $DERIVED_ROOT/synth/windows_<split>.npz  (split = train, val, test, test_eesm19)
  X        float16 (n, 320, 3)   32 Hz × 10 s × 3축 (g). float16 오차는 약 0.001 g
  fine     int16   (n,)          window 안 valid sample의 최빈 세부 label (-1: valid 50% 미만)
  purity   float16 (n,)          최빈 label 비율. bout 경계 window는 1보다 작음
  yA, yB   int16   (n,)          router label (common.ROUTER). -1 = 학습 제외
  dataset  int8    (n,)          0 realworld, 1 wesad, 2 bid, 3 eesm19 (dataset shortcut probe용)
  day, t   int16, int32          하루 번호, 하루 안 window 순서
"""
import argparse, json
import numpy as np, pandas as pd
from common import FS, FINE, ROUTER, router_labels
from synth import SYNTH, Assembler, load_days, rec_index

DS_ID = {"realworld": 0, "wesad": 1, "bid": 2, "eesm19": 3}


def window_day(sig, day, win_s=10, stride_s=10, min_valid=0.5):
    W, S = int(win_s * FS), int(stride_s * FS)
    n = (len(sig["acc"]) - W) // S + 1
    st = np.arange(n) * S
    ix = st[:, None] + np.arange(W)[None]
    v = sig["valid"][ix]; f = np.where(v, sig["fine"][ix], -1)
    labs = np.unique(f[f >= 0])
    cnt = np.stack([(f == k).sum(1) for k in labs], 1) if len(labs) else np.zeros((n, 1), int)
    vf = v.mean(1)
    mode = labs[cnt.argmax(1)] if len(labs) else np.full(n, -1)
    purity = cnt.max(1) / np.maximum(v.sum(1), 1)
    # valid여도 label이 전부 -1이면 (WESAD 5/6/7 구간 등) argmax가 엉뚱한 label을 주므로 제외
    fine = np.where((vf >= min_valid) & (cnt.max(1) > 0), mode, -1).astype(np.int16)
    blk = sig["block"][st + W // 2]
    ds = np.array([DS_ID[day["blocks"][b]["dataset"]] for b in blk], np.int8)
    return dict(X=sig["acc"][ix].astype(np.float16), fine=fine, purity=purity.astype(np.float16),
                yA=router_labels(fine, "A"), yB=router_labels(fine, "B"), dataset=ds, t=np.arange(n, dtype=np.int32))


def build(split, asm, **kw):
    days = load_days(split)
    parts = []
    for i, d in enumerate(days):
        w = window_day(asm(d), d, **kw); w["day"] = np.full(len(w["t"]), i, np.int16)
        parts.append(w)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez(SYNTH / f"windows_{split}.npz", **out)
    return out


def stats(split, w):
    rows = []
    for cond in ["A", "B"]:
        y = w["y" + cond]
        for c, name in enumerate(ROUTER[cond]["classes"]):
            m = y == c
            rows.append(dict(split=split, cond=cond, cls=name, windows=int(m.sum()), share=m.mean(),
                             **{f"from_{k}": int((m & (w["dataset"] == v)).sum()) for k, v in DS_ID.items()}))
        rows.append(dict(split=split, cond=cond, cls="(제외 -1)", windows=int((y < 0).sum()), share=(y < 0).mean()))
    return pd.DataFrame(rows)


def plot_day(split, day_id, asm):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    days = {d["id"]: d for d in load_days(split)}
    d = days[day_id]; sig = asm(d); w = window_day(sig, d)
    h = np.arange(len(w["t"])) * 10 / 3600
    X = w["X"].astype(np.float32); mag = np.linalg.norm(X, axis=2)
    fig, ax = plt.subplots(4, 1, figsize=(14, 8), sharex=True, gridspec_kw=dict(height_ratios=[2, 2, 1, 1]))
    ax[0].plot(h, mag.std(1), lw=.5); ax[0].set_ylabel("|acc| std (g)"); ax[0].set_yscale("symlog", linthresh=0.01)
    ang = np.degrees(np.arctan2(X[:, :, 2].mean(1), np.hypot(X[:, :, 0].mean(1), X[:, :, 1].mean(1))))
    ax[1].plot(h, ang, lw=.5); ax[1].set_ylabel("z angle (°)")
    for a, cond in [(ax[2], "A"), (ax[3], "B")]:
        cl = ROUTER[cond]["classes"]
        y = w["y" + cond].astype(float); y[y < 0] = np.nan
        a.scatter(h, y, s=1, c=y, cmap="tab10", vmin=0, vmax=9)
        a.set_yticks(range(len(cl))); a.set_yticklabels(cl, fontsize=7); a.set_ylabel(cond)
    for a in ax:   # 출처 경계
        for b in d["blocks"]:
            if b["dataset"] in ("bid", "eesm19"): a.axvline(b["offset"] / FS / 3600, color="k", lw=.8)
    ax[-1].set_xlabel("hours from day start")
    ax[0].set_title(f"{day_id}: day = RealWorld {d['rw_subject']} + WESAD {d['wesad_subject']}, night = {d['night']}")
    fig.tight_layout(); p = SYNTH / f"day_{day_id}.png"; fig.savefig(p, dpi=110); plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs="*", default=["train", "val", "test", "test_eesm19"])
    ap.add_argument("--plot", nargs="*", default=[], help="그림을 그릴 day id (예: test_000)")
    a = ap.parse_args()
    asm = Assembler(rec_index())
    allstats = []
    for split in a.split:
        w = build(split, asm)
        print(f"{split}: {len(w['t'])} windows, X {w['X'].nbytes / 1e9:.2f} GB, purity<1 {np.mean(w['purity'] < 1):.1%}", flush=True)
        allstats.append(stats(split, w))
    if allstats:
        df = pd.concat(allstats); df.to_csv(SYNTH / "window_stats.csv", index=False)
        with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
            print(df.to_string(index=False))
    for day_id in a.plot:
        print("그림:", plot_day(day_id.rsplit("_", 1)[0], day_id, asm))


if __name__ == "__main__":
    main()
