"""v1(12-06 최종 R3) 지표 검산. 새로 학습하지 않고 저장된 예측만 다시 읽습니다.

  1. test WESAD moving recall 0.222의 분모와 합성 하루 경계 여부
  2. val에서 R3 오류 중 BID sleep/wake가 차지하는 몫 (oracle과의 차이 분해)
  3. test와 EESM19 점수의 subject 단위 bootstrap 95% CI

입력 (Drive 백업에서 받은 것):
  FOLLOWUP_ROOT  10_router_followup/ (results/*.npz)
  DERIVED_ROOT   derived/exp9_teamsplit/ (synth/days_*.json만 씀)

  python check_v1.py [--boot 1000]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

REPO = Path(__file__).resolve().parents[2]
FOLLOWUP = Path(os.environ.get("FOLLOWUP_ROOT", REPO / "_derived" / "router_followup_drive" / "10_router_followup"))
DERIVED = Path(os.environ.get("DERIVED_ROOT", REPO / "_derived" / "exp9_teamsplit"))
RES = FOLLOWUP / "results"

DS = {0: "RealWorld", 1: "WESAD", 2: "BID", 3: "EESM19"}
SLEEP, STILL, MOVING = 0, 1, 2


def macro_f1(y, p):
    return f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0)


def recall(y, p, c):
    m = y == c
    return float((p[m] == c).mean()) if m.any() else np.nan


def sleep_wake_f1(y, p):
    return f1_score(y != SLEEP, p != SLEEP, average="macro")


def wesad_moving(d):
    y, p, ds, day = d["y"], d["prediction"], d["dataset"], d["day"]
    idx = np.where((ds == 1) & (y == MOVING))[0]
    n = len(ds)
    near = [any(ds[j] != 1 or day[j] != day[i] for j in range(max(i - 1, 0), min(i + 2, n))) for i in idx]
    print(f"[1] test WESAD moving: {len(idx)} windows ({np.unique(day[idx]).size}일), recall {np.mean(p[idx] == MOVING):.3f}, "
          f"±1 window 안에 다른 dataset·day 경계 {sum(near)}/{len(idx)}")
    print("    WESAD 원본 label은 S1에서 모두 still이므로, moving은 합성 경계의 window label(최빈값)과 dataset(가운데 sample)이 어긋난 것")


def bid_share():
    d = np.load(RES / "08_router3_predictions.npz")
    y, ds, r = d["y_true"], d["dataset"], d["existing_R3"]
    m = y >= 0
    f = lambda p: macro_f1(y[m], p[m])
    sw = m & ((y == SLEEP) != (r == SLEEP))
    bid = sw & (ds == 2)

    def fixed(mask):
        q = r.copy()
        q[mask] = y[mask]
        return f(q)

    err = m & (y != r)
    print(f"[2] val R3 macro F1 {f(r):.4f} (oracle hierarchical {f(d['hierarchical_oracle']):.4f})")
    print(f"    오류 {err.sum()}개 중 sleep/wake {sw.sum()}개, 그중 BID {bid.sum()}개 ({bid.sum() / err.sum():.1%}): "
          f"W→sleep {(bid & (y != SLEEP)).sum()}, sleep→wake {(bid & (y == SLEEP)).sum()}")
    print(f"    BID W→sleep만 고치면 {fixed(bid & (y != SLEEP)):.4f}, BID sleep/wake 전부 고치면 {fixed(bid):.4f}, "
          f"still↔moving만 고치면 {fixed(err & (y != SLEEP) & (r != SLEEP)):.4f}")


def window_subjects(split, ds, day):
    days = json.loads((DERIVED / "synth" / f"days_{split}.json").read_text())
    key = {0: "rw_subject", 1: "wesad_subject"}
    subj = np.empty(len(ds), dtype=object)
    for i, dd in enumerate(days):
        night = dd["night"].split("/")[1]
        for k, v in key.items():
            subj[(day == i) & (ds == k)] = f"{DS[k]}:{dd[v]}"
        for k in (2, 3):
            subj[(day == i) & (ds == k)] = f"{DS[k]}:{night}"
    return subj


def boot_ci(split, n_boot, rng):
    d = np.load(RES / f"10_R3_{split}_predictions.npz")
    y, p, ds, day = d["y"], d["prediction"], d["dataset"], d["day"]
    m = y >= 0
    y, p, ds, day = y[m], p[m], ds[m], day[m]
    subj = window_subjects(split, ds, day)
    groups = {k: np.unique(subj[ds == k]) for k in DS if (ds == k).any()}
    rows = {s: np.where(subj == s)[0] for g in groups.values() for s in g}
    metrics = {"macro F1": lambda y, p, ds: macro_f1(y, p)}
    if (ds == 2).any():
        metrics["BID wake recall"] = lambda y, p, ds: recall((y[ds == 2] != SLEEP).astype(int), (p[ds == 2] != SLEEP).astype(int), 1)
        metrics["BID sleep/wake F1"] = lambda y, p, ds: sleep_wake_f1(y[ds == 2], p[ds == 2])
    if (ds == 3).any():
        metrics["EESM19 sleep/wake F1"] = lambda y, p, ds: sleep_wake_f1(y[ds == 3], p[ds == 3])
        metrics["EESM19 wake recall"] = lambda y, p, ds: recall((y[ds == 3] != SLEEP).astype(int), (p[ds == 3] != SLEEP).astype(int), 1)
    if (ds == 0).any():
        metrics["RW moving recall"] = lambda y, p, ds: recall(y[ds == 0], p[ds == 0], MOVING)
    point = {k: fn(y, p, ds) for k, fn in metrics.items()}
    samples = {k: [] for k in metrics}
    for _ in range(n_boot):
        # dataset마다 subject를 따로 복원추출 (dataset 비율은 고정)
        idx = np.concatenate([rows[s] for g in groups.values() for s in rng.choice(g, len(g))])
        for k, fn in metrics.items():
            samples[k].append(fn(y[idx], p[idx], ds[idx]))
    n_subj = ", ".join(f"{DS[k]} {len(g)}" for k, g in groups.items())
    print(f"[3] {split} (subject 수: {n_subj}, bootstrap {n_boot}회)")
    for k in metrics:
        lo, hi = np.nanpercentile(samples[k], [2.5, 97.5])
        print(f"    {k:22s} {point[k]:.3f} [{lo:.3f}, {hi:.3f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    wesad_moving(np.load(RES / "10_R3_test_predictions.npz"))
    bid_share()
    rng = np.random.default_rng(a.seed)
    for split in ["test", "test_eesm19"]:
        boot_ci(split, a.boot, rng)


if __name__ == "__main__":
    main()
