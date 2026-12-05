"""합성 하루 생성기: 낮(RealWorld activity bout + WESAD bout) → 밤(BID 6–8 h).

데이터를 복사하지 않고 "레시피"(어느 recording의 어디서부터 몇 sample)만 JSON으로 저장합니다.
실제 신호는 assemble()이 통일 포맷에서 잘라 붙입니다.

  python synth.py                                  # splits.json + days_{train,val,test,test_eesm19}.json
  python synth.py --split-file team_splits.csv     # 팀 공용 split 파일을 그대로 사용 (권장)

split (팀 규칙, subject 단위):
  BID, RealWorld, WESAD   train / val / test 약 60/20/20 (val, test = round(0.2 n), 나머지 train)
  EESM19                  20명 전부 external test. 학습·모델 선정·전처리 선정에 쓰지 않음
--split-file이 없으면 seed 42로 위 비율의 split을 직접 만듭니다. 인원 수는 팀 split(BID 29/9/9,
RealWorld·WESAD 9/3/3)과 같지만 누가 어디에 들어가는지는 팀 파일과 다를 수 있습니다.
split 파일 형식: CSV(dataset, subject, split 열) 또는 JSON {dataset: {split: [subject, ...]}}.
split 이름은 train / val(validation) / test / external_test.

합성 하루 (밤 1개당 하루 1개. 낮은 같은 split의 RealWorld 1명 + WESAD 1명):
  train / val / test   밤 = BID 해당 split
  test_eesm19          밤 = EESM19 전원, 낮 = test subject (EESM19 쪽 최종 평가용)
label이 min_night_labeled_h보다 적은 밤은 쓰지 않음 (예: EESM19 sub-005 ses-003은 1.8 h).
"""
import argparse, json, random
from pathlib import Path
from collections import OrderedDict
import numpy as np
from common import DERIVED, FS, RW_ACTS, list_recs, load_rec

SYNTH = DERIVED / "synth"
DEFAULT = dict(day_minutes=240.0, night_hours=[6.0, 8.0], realworld_bout_min=[1.0, 5.0],
               wesad_bout_min=[3.0, 10.0], p_realworld=0.5, val_frac=0.2, test_frac=0.2, min_night_labeled_h=3.0,
               seed=42, split_file="")
SPLITS = ["train", "val", "test"]
SPLIT_ALIAS = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test",
               "external_test": "external_test", "external": "external_test"}
DS_ALIAS = {"bid": "bid", "bidsleep": "bid", "realworld": "realworld", "realworldhar": "realworld",
            "wesad": "wesad", "eesm19": "eesm19"}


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


def make_splits(idx, val_frac, test_frac, seed):
    sp = {}
    for ds in ["bid", "realworld", "wesad"]:
        subs = sorted(idx.get(ds, {}))
        random.Random(f"{seed}-{ds}").shuffle(subs)
        kv, kt = round(len(subs) * val_frac), round(len(subs) * test_frac)
        sp[ds] = {"train": sorted(subs[kv + kt:]), "val": sorted(subs[:kv]), "test": sorted(subs[kv:kv + kt])}
    sp["eesm19"] = {"external_test": sorted(idx.get("eesm19", {}))}
    return sp


def read_split_file(path, idx):
    """팀 split 파일 → {dataset: {split: [subject]}}. 모르는 subject가 있으면 멈춤."""
    path = Path(path)
    if path.suffix == ".json":
        raw = json.loads(path.read_text())
        rows = [(ds, s, sp) for ds, d in raw.items() for sp, subs in d.items() for s in subs]
    else:
        import pandas as pd
        df = pd.read_csv(path)
        df.columns = [c.strip().lower() for c in df.columns]
        rows = list(df[["dataset", "subject", "split"]].astype(str).itertuples(index=False, name=None))
    sp, unknown = {}, []
    for ds, s, name in rows:
        ds = DS_ALIAS.get("".join(ch for ch in ds.lower() if ch.isalnum()), ds)
        name = SPLIT_ALIAS.get(name.strip().lower())
        if ds not in ("bid", "realworld", "wesad", "eesm19") or name is None or s not in idx.get(ds, {}):
            unknown.append((ds, s, name)); continue
        sp.setdefault(ds, {}).setdefault(name, []).append(s)
    if unknown:
        raise SystemExit(f"split 파일에서 해석 못 한 행 {len(unknown)}개 (dataset, subject, split): {unknown[:10]}")
    for ds in ["bid", "realworld", "wesad"]:
        d = sp.setdefault(ds, {})
        for name in SPLITS: d[name] = sorted(d.get(name, []))
        miss = sorted(set(idx.get(ds, {})) - {s for v in d.values() for s in v})
        if miss: print(f"  주의: split 파일에 없는 {ds} subject {len(miss)}명은 쓰지 않음: {miss}")
        if d.get("external_test"): raise SystemExit(f"{ds}에 external_test가 있음. EESM19만 external test")
    sp.setdefault("eesm19", {})["external_test"] = sorted(sp["eesm19"].get("external_test", []) + sp["eesm19"].pop("test", []))
    bad = {k for k in sp["eesm19"] if k != "external_test" and sp["eesm19"][k]}
    if bad: raise SystemExit(f"EESM19는 external test 전용인데 split 파일에 {bad}가 있음")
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
    # (하루 split, 밤 데이터셋, 밤 subject split, 낮 subject split)
    plans = [("train", "bid", "train", "train"), ("val", "bid", "val", "val"), ("test", "bid", "test", "test"),
             ("test_eesm19", "eesm19", "external_test", "test")]
    min_lab = cfg["min_night_labeled_h"] * 3600 * FS
    for j, (split, night_ds, night_split, day_split) in enumerate(plans):
        rng = np.random.default_rng([cfg["seed"], j])
        nights = [(night_ds, s, r) for s in sp[night_ds].get(night_split, [])
                  for r in idx.get(night_ds, {}).get(s, []) if r["n_lab"] >= min_lab]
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
    if cfg["split_file"]:
        sp = read_split_file(cfg["split_file"], idx); print(f"split: {cfg['split_file']}")
    else:
        sp = make_splits(idx, cfg["val_frac"], cfg["test_frac"], cfg["seed"])
        print(f"split: seed {cfg['seed']}로 직접 생성 (팀 split 파일이 있으면 --split-file로 넘기세요)")
    for ds, d in sp.items():
        print(f"  {ds}: " + " / ".join(f"{k} {len(v)}" for k, v in d.items()))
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
