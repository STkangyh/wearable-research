"""EESM19(GENEActiv) 걷기 기준 방향 재판정 (README 7-6). label은 쓰지 않습니다.

12-06 노트북 07이 저장한 걷기 후보 window(`router_followup/results/12_eesm19_walk_windows.csv`)만 읽으므로
raw EESM19 없이 Mac에서 돕니다. 판정 규칙은 노트북 07과 같고(후보 6개 이상, recording 2개 이상,
|중앙값| >= 0.5, 부호 일치율 >= 0.9, recording 간 같은 부호), 축만 X / Y / Z로 바꿔 봅니다.

GENEActiv 축 (Instructions for Use 1.2 rev 7, p.19 그림): +Y = crown 쪽 = 전완 방향, X = 12시 방향(전완을 가로지름),
Z = 화면에 수직. 팔을 늘어뜨렸을 때 +Y는 왼손이면 아래(손 쪽), 오른손이면 위.

  python eesm19_axis_recheck.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parent / "router_followup" / "results"


def judge(d, ax, min_abs=0.5, min_agree=0.9):
    if len(d) < 6:
        return "걷기 부족"
    if d.recording.nunique() < 2:
        return "recording 1개"
    v = d["g" + ax]
    if abs(v.median()) < min_abs:
        return "성분 부족"
    if max((v > 0).mean(), (v < 0).mean()) < min_agree:
        return "부호 불일치"
    s = np.sign(d.groupby("recording")["g" + ax].median())
    if not (s.eq(1).all() or s.eq(-1).all()):
        return "recording 간 불일치"
    return "통과" + ("+" if v.median() > 0 else "−")


def main():
    w = pd.read_csv(RES / "12_eesm19_walk_windows.csv")
    r = pd.read_csv(RES / "12_eesm19_walk_recordings.csv")
    w = w.merge(r[["subject", "recording", "total_windows"]], on=["subject", "recording"])
    w = w.sort_values(["subject", "recording", "window"])
    w["bout"] = (w.groupby(["subject", "recording"]).window.diff() != 1).cumsum()
    w["bout_len"] = w.bout.map(w.groupby("bout").size())
    pos = w.window / w.total_windows

    h = r.total_windows * 10 / 3600
    print(f"recording 길이 {h.min():.1f}–{h.max():.1f} h (중앙값 {h.median():.1f}), 걷기 후보 {len(w)}개, "
          f"처음·끝 5% 안 {((pos < .05) | (pos > .95)).mean():.0%}, 1분(6 window) 이상 이어진 후보 {(w.bout_len >= 6).mean():.0%}")

    for name, d in [("전체 후보", w), ("1분 이상 bout", w[w.bout_len >= 6])]:
        g = np.abs(d[["gx", "gy", "gz"]].to_numpy())
        top = np.bincount(g.argmax(1), minlength=3) / len(g)
        print(f"\n[{name}] window {len(d)}개, 중력 성분 |중앙값| X {np.median(g[:, 0]):.2f} Y {np.median(g[:, 1]):.2f} "
              f"Z {np.median(g[:, 2]):.2f}, 가장 큰 축 비율 X {top[0]:.0%} Y {top[1]:.0%} Z {top[2]:.0%}")
        res = pd.DataFrame({ax.upper(): {s: judge(dd, ax) for s, dd in d.groupby("subject")} for ax in "xyz"})
        for ax in res:
            print(f"  {ax}: {res[ax].value_counts().to_dict()}")
        ok = {s: [ax + v[2:] for ax, v in row.items() if v.startswith("통과")] for s, row in res.iterrows()}
        print("  통과한 subject:", {s: v for s, v in ok.items() if v} or "없음")


if __name__ == "__main__":
    main()
