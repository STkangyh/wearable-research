# wearable-research

웨어러블 데이터셋 5종(WESAD, RealWorld HAR, EESM19, BID Sleep, MIMIC-BP)을 결합한 연구 프로젝트입니다.

## 폴더 구조

```
wearable-research/
├── data/                  원본 데이터 (수정 금지, git 제외)
│   ├── eesm19/            EESM19 (sub-019, sub-020), BIDS 구조
│   ├── wesad/WESAD/       WESAD (S2–S17)
│   ├── realworld2016/     RealWorld HAR (proband1–15)
│   ├── multinight_hr_acc/ BID Sleep (Bidslab00–68)
│   └── mimic_bp/          MIMIC-BP (npy/, split txt)
├── code/
│   ├── eesm19_analysis/   EESM19 분석, sub-019 요약, IMU sleep staging baseline (sleep_baseline/)
│   ├── overview/          데이터셋 구조 집계 스크립트
│   ├── exp9/              9번 실험: 데이터 통일, 합성 하루, router window
│   └── astrago_image/     Astrago GPU 서버용 Docker 이미지와 GPU 점검 스크립트
├── _derived/           code/exp9가 만드는 중간 산출물. git 제외
├── _cache/                이전에 orca가 만든 9번 주제 중간 결과 (합성 하루, expert). git 제외
├── HANDOFF.md             이전 작업 맥락 정리 (아래 "경로 변경" 참고)
└── README.md
```

## 경로 변경 (2026-11-27)

`~/Downloads/Dataset`에서 이 구조로 정리했습니다. HANDOFF.md는 예전 경로 기준이니 아래처럼 바꿔 읽으세요.

| HANDOFF.md의 경로 | 현재 경로 |
|---|---|
| `Downloads/Dataset/<데이터셋>` | `data/<데이터셋>` |
| `eesm19/_analysis/` | `code/eesm19_analysis/` |
| `_overview/` | `code/overview/` |
| `astrago_image/` | `code/astrago_image/` |

스크립트는 모두 이 구조 기준으로 데이터 경로를 찾습니다. 데이터가 다른 곳에 있으면 환경 변수로 지정합니다.
- `code/overview/*.py`: `DATA_ROOT` (기본값: `data/`)
- `code/eesm19_analysis/sleep_baseline/*.py`, `sub019_summary.py`: `EESM19_ROOT` (기본값: `data/eesm19`)
- `code/eesm19_analysis/epoch_features.py`, `check_alignment.py`: EESM19 폴더 경로를 첫 번째 인자로 받음
