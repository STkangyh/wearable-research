"""합성 하루 생성기: 낮(RealWorld activity bout + WESAD bout) → 밤(BID 또는 EESM19 6–8 h).

데이터를 복사하지 않고 "레시피"(어느 recording의 어디서부터 몇 sample)만 JSON으로 저장합니다.
실제 신호는 assemble()이 통일 포맷에서 잘라 붙입니다.

  python synth.py                    # splits.json + days_{train,test,test_eesm19}.json
  python synth.py --day-minutes 360 --seed 1

split (데이터셋마다 subject 단위):
  train / test        BID, RealWorld, WESAD, EESM19 각각 subject의 75% / 25%
                      train 밤 = BID train + EESM19 train (sleep 출처를 두 기기로: dataset shortcut 완화)
                      test 밤 = BID test. 밤 1개당 하루 1개
  test_eesm19         EESM19 test subject의 밤 + test subject의 낮 (EESM19 쪽 성능을 따로 보려고)
label이 min_night_labeled_h보다 적은 밤은 쓰지 않음 (예: EESM19 sub-005 ses-003은 1.8 h).
한 하루 안의 낮은 RealWorld 1명 + WESAD 1명으로 구성 (한 사람의 하루를 흉내).
"""
import argparse, json, random
from collections import OrderedDict
import numpy as np
from common import DERIVED, FS, RW_ACTS, list_recs, load_rec

SYNTH = DERIVED / "synth"
DEFAULT = dict(day_minutes=240.0, night_hours=[6.0, 8.0], realworld_bout_min=[1.0, 5.0],
               wesad_bout_min=[3.0, 10.0], p_realworld=0.5, test_frac=0.25, min_night_labeled_h=3.0, seed=0)


def rec_index():
    """{dataset: {subject: [(rec, n, path, first_labeled, last_labeled)]}}"""
    idx = {}
    for ds in ["realworld", "wesad", "bid", "eesm19"]:
        for p in list_recs(ds):
            r = load_rec(p)
            m, lab = r["meta"], np.flatnonzero(r["fine"] >= 0)
            if not len(lab):
                continue
            idx.setdefault(ds, {}).setdefault(m["subject"], []).append(
                dict(rec=m["rec"], n=m["n"], path=str(p), lab0=int(lab[0]), lab1=int(lab[-1]) + 1, n_lab=len(lab)))
    return idx


def make_splits(idx, test_frac, seed):
    sp = {}
    for ds in ["bid", "realworld", "wesad", "eesm19"]:
        subs = sorted(idx.get(ds, {}))
        if not subs: sp[ds] = {"train": [], "test": []}; continue
        random.Random(f"{seed}-{ds}").shuffle(subs)
        k = max(1, round(len(subs) * test_frac))
        sp[ds] = {"train": sorted(subs[k:]), "test": sorted(subs[:k])}
    return sp


def _bout(rng, ds, rec, lo_min, hi_min):
    L = int(rng.uniform(lo_min, hi_min) * 60 * FS)
    a, b = rec["lab0"], rec["lab1"]
    L = min(L, b - a)
    s = int(rng.integers(a, b - L + 1))
    return dict(dataset=ds, subject=None, rec=rec["rec"], src_start=s, length=L)


def make_day(rng, cfg, idx, rw_sub, wesad_sub, night_ds, night_sub, night_rec):
    blocks, total = [], 0
    target = int(cfg["day_minutes"] * 60 * FS)
    rw_by_act = {}
    for r in idx["realworld"][rw_sub]:
        rw_by_act.setdefault(r["rec"].split("_")[0], []).append(r)
    acts = [a for a in RW_ACTS if a in rw_by_act]
    while total < target:
        if rng.random() < cfg["p_realworld"]:   # activity를 먼저 고르고 (class 균형) 그 안에서 part
            act = acts[rng.integers(len(acts))]
            parts = rw_by_act[act]
            b = _bout(rng, "realworld", parts[rng.integers(len(parts))], *cfg["realworld_bout_min"]); b["subject"] = rw_sub
        else:
            recs = idx["wesad"][wesad_sub]
            b = _bout(rng, "wesad", recs[rng.integers(len(recs))], *cfg["wesad_bout_min"]); b["subject"] = wesad_sub
        b["length"] = min(b["length"], target - total)
        blocks.append(b); total += b["length"]
    # 밤: label 시작부터 6–8 h (밤이 더 짧으면 전부). 잠드는 구간을 살리려고 앞에서부터 자름
    L = int(rng.uniform(*cfg["night_hours"]) * 3600 * FS)
    L = min(L, night_rec["lab1"] - night_rec["lab0"])
    blocks.append(dict(dataset=night_ds, subject=night_sub, rec=night_rec["rec"], src_start=night_rec["lab0"], length=L))
    off = 0
    for b in blocks:
        b["offset"] = off; off += b["length"]
    return dict(rw_subject=rw_sub, wesad_subject=wesad_sub, night=f"{night_ds}/{night_sub}/{night_rec['rec']}",
                n=off, blocks=blocks)


def make_days(cfg, idx, sp):
    out = {}
    plans = [("train", ["bid", "eesm19"], "train"), ("test", ["bid"], "test"), ("test_eesm19", ["eesm19"], "test")]
    min_lab = cfg["min_night_labeled_h"] * 3600 * FS
    for j, (split, night_dss, day_split) in enumerate(plans):
        rng = np.random.default_rng([cfg["seed"], j])
        nights = [(nd, s, r) for nd in night_dss for s in sp[nd][day_split]
                  for r in idx.get(nd, {}).get(s, []) if r["n_lab"] >= min_lab]
        rw = sp["realworld"][day_split]; we = sp["wesad"][day_split]
        days = []
        for i, (night_ds, s, r) in enumerate(nights):   # 낮 subject는 돌아가며 배정 (모든 subject가 고르게 쓰이게)
            days.append(dict(id=f"{split}_{i:03d}", **make_day(rng, cfg, idx, rw[i % len(rw)], we[(i * 7 + 3) % len(we)], night_ds, s, r)))
        out[split] = days
    return out


class Assembler:
    """레시피 → 신호. 최근에 쓴 recording을 메모리에 들고 있음."""
    def __init__(self, idx, max_cached=48):
        self.path = {(ds, s, r["rec"]): r["path"] for ds, subs in idx.items() for s, recs in subs.items() for r in recs}
        self.cache, self.max_cached = OrderedDict(), max_cached

    def _get(self, key):
        if key in self.cache:
            self.cache.move_to_end(key); return self.cache[key]
        r = load_rec(self.path[key]); self.cache[key] = r
        if len(self.cache) > self.max_cached: self.cache.popitem(last=False)
        return r

    def __call__(self, day):
        n = day["n"]
        acc = np.zeros((n, 3), np.float32); fine = np.full(n, -1, np.int16)
        valid = np.zeros(n, bool); block = np.zeros(n, np.int16)
        for i, b in enumerate(day["blocks"]):
            r = self._get((b["dataset"], b["subject"], b["rec"]))
            s, o, L = b["src_start"], b["offset"], b["length"]
            acc[o:o + L] = r["acc"][s:s + L]; fine[o:o + L] = r["fine"][s:s + L]
            valid[o:o + L] = r["valid"][s:s + L]; block[o:o + L] = i
        return dict(acc=acc, fine=fine, valid=valid, block=block)


def load_days(split):
    return json.loads((SYNTH / f"days_{split}.json").read_text())


def main():
    ap = argparse.ArgumentParser()
    for k, v in DEFAULT.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v[0]) if isinstance(v, list) else type(v),
                        nargs=2 if isinstance(v, list) else None, default=v)
    cfg = vars(ap.parse_args())
    idx = rec_index()
    missing = [d for d in ["bid", "realworld", "wesad"] if d not in idx]
    if missing:
        raise SystemExit(f"통일 포맷이 없음: {missing}. 먼저 python unify.py")
    sp = make_splits(idx, cfg["test_frac"], cfg["seed"])
    days = make_days(cfg, idx, sp)
    SYNTH.mkdir(parents=True, exist_ok=True)
    (SYNTH / "config.json").write_text(json.dumps(cfg, indent=1))
    (SYNTH / "splits.json").write_text(json.dumps(sp, indent=1))
    for split, dd in days.items():
        (SYNTH / f"days_{split}.json").write_text(json.dumps(dd))
        h = sum(d["n"] for d in dd) / FS / 3600
        nd = {}
        for d in dd: nd.setdefault(d["night"].split("/")[0], set()).add(d["night"].split("/")[1])
        print(f"{split}: {len(dd)} days, {h:.0f} h, 밤 " + ", ".join(f"{k} {len(v)}명" for k, v in nd.items()) + ", "
              f"RealWorld {sorted({d['rw_subject'] for d in dd})}, WESAD {sorted({d['wesad_subject'] for d in dd})}")
    print(f"→ {SYNTH}")


if __name__ == "__main__":
    main()
