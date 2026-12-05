# Wearable 멀티 데이터셋 연구: 인수인계 문서

이전 작업 대화(Claude)의 맥락을 정리한 문서입니다. 이 문서를 받은 에이전트는 여기서부터 이어서 진행하면 됩니다.

## 0. 사용자와 작업 방식

- 답변은 한국어로 하되, 기술 용어는 영어로 씁니다 (예: overfitting, sampling rate, Cohen's kappa).
- 메시지가 "??"로 끝나면 질문이 아니라 문제 지적입니다. 설명하지 말고 바로 고칩니다.
- 로컬 장비는 Apple Silicon Mac (arm64)이고 GPU는 없습니다. 무거운 학습은 PyTorch `mps` backend, Colab, Astrago GPU 서버(`code/astrago_image/` 참고)를 씁니다.

## 1. 프로젝트 목표

공개 웨어러블 데이터셋 5종을 섞어서 할 연구 주제를 정하고 모델링까지 진행합니다.
현재 진행하기로 한 주제는 **9번: 24h wearable pipeline + task routing**입니다 (상세는 5절).

## 2. 데이터 위치 (사용자 Mac)

루트: 예전 `~/Downloads/Dataset/` (지금은 이 저장소의 `data/`. README.md의 경로 변경 표 참고)

| 폴더 | 데이터셋 | 용량 |
|---|---|---|
| `wesad/WESAD/` | WESAD (S2–S17, S1·S12 없음) | 17 GB |
| `realworld2016/` | RealWorld HAR (proband1–15) | 3.9 GB |
| `eesm19/` | EESM19 (OpenNeuro ds005185, BIDS 구조). Mac은 sub-019·020 전체, Astrago 서버는 여기에 sub-001~018의 label 밤 actigraphy·scoring·diary 추가 (`code/server/`) | 39 GB (서버 42 GB) |
| `multinight_hr_acc/a-multi-night-instantaneous-heart-rate-and-accelerometry-dataset-with-eeg-sleep-stage-labels-1.0.1/` | BID Sleep (Bidslab00–68, 47명) | 28 GB |
| `mimic_bp/` | MIMIC-BP (`npy/`, split txt, read_data.py) | 5.2 GB |
| `_overview/` | 데이터셋 구조 집계 스크립트 | |
| `eesm19/_analysis/` | EESM19 분석과 IMU sleep staging baseline 코드·결과 | |

참고 스프레드시트 (비공개, 링크는 로컬 `HANDOFF.local.md`에 있음):
- Wearable 데이터셋 5종 개요 (시트: 개요, 데이터셋 설명, 통합 시 주의사항, Sleep label 매핑, 용어집)
- RealWorld HAR activity class

## 3. 데이터셋별 확인된 사항 (직접 열어서 확인함)

### WESAD
- 15명이고 1인당 약 100분입니다. 실험실에서 baseline → amusement → stress(TSST) → meditation 순서로 진행했고, 대부분 앉은 자세입니다.
- `SX/SX.pkl`은 dict이고 `encoding="latin1"`로 열어야 합니다. 키는 `signal{chest, wrist}`, `label`, `subject`입니다.
  - chest (RespiBAN, 700 Hz): ACC, ECG, EMG, EDA, Temp, Resp
  - wrist (E4): ACC 32 Hz (**단위 1/64 g**), BVP 64 Hz, EDA 4 Hz, TEMP 4 Hz
  - `label`은 700 Hz입니다. 0 = transient, 1 = baseline, 2 = stress, 3 = amusement, 4 = meditation, 5/6/7 = 무시
- `SX_quest.csv`에 프로토콜 구간(mm.ss)과 self-report(PANAS, STAI, SAM, SSSQ)가 있습니다. **bRead, fRead, sRead는 readme에서 무시하라고 함.**
- 프로토콜 라벨 구간 합은 12.9 h입니다 (Read 구간 제외).
- pkl 한 개가 0.8–1 GB라 메모리 3 GB 환경에서는 로딩 중 프로세스가 죽었습니다. 피험자 단위로 하나씩 로드하세요.

### RealWorld HAR
- 15명, 8 activity: climbingdown, climbingup, jumping, lying, running, sitting, standing, walking
- `probandN/data/{acc,gyr,mag,lig,mic,gps}_{activity}_csv.zip` 안에 부위별 csv가 있습니다. 컬럼은 `id, attr_time(ms), attr_x/y/z`입니다.
  - 부위 7곳: chest, forearm, head, shin, thigh, upperarm, waist
- acc, gyr, mag, light는 50 Hz, mic(dB)는 약 1.4 Hz, GPS는 약 0.1 Hz입니다. **acc 단위는 m/s²** (9.81로 나눠야 함).
- light, mic, GPS에는 forearm이 없습니다.
- 예외: proband 4·7·14의 climbing zip은 안에 `*_1_csv.zip` 같은 중첩 zip이 들어 있습니다. proband 2의 climbingup에는 forearm 파일이 없습니다.
- forearm acc 기준 총 17.6 h입니다. activity당 약 10분이고 jumping만 약 1.6분입니다.

### EESM19 (Aarhus, ear-EEG sleep)
- 전체 20명입니다. Mac에는 sub-019, sub-020 전체만 있고, 서버에는 20명 모두의 ses-001~004 actigraphy·scoring·diary가 있습니다 (EEG 원본은 019·020만).
- 20명 모두 PSG label이 ses-001부터 ses-004까지만 있습니다. session 수는 사람마다 4–16개입니다.
- actigraphy: `sub-XXX/ses-YYY/beh/*_acq-acti_physio.tsv.gz`
  - GENEActiv 100 Hz, 컬럼 `Times (datenum), xacc, yacc, zacc, light, temp, buttonPress`, 단위 g
- scoring: `eeg/*_acq-scoring1_events.tsv`, `scoring2`. 30 s epoch이고 onset은 recording start 기준 초입니다.
  - 코드는 **추정값**입니다: 1=W, 2=REM, 3=N1, 4=N2, 5=N3, 7=artifact (논문 doi:10.1038/s41598-019-53115-3 확인 필요)
- 시작 시각: `sub-XXX_sessions.tsv`의 `sessionsStartTime` (MATLAB datenum)
- **시간 정렬 이슈**: sub-019 ses-002와 sub-020 ses-004는 sessions.tsv 시각이 diary의 "Start of recording"보다 정확히 1시간 늦습니다.
  - diary `writtenTime`은 float이라 "22.4"가 22:40을 뜻하니 파싱에 주의하세요.
  - 이 두 밤은 +1 h 보정하면 됩니다 (label을 쓰지 않는 보정). sub-019 ses-003은 정상입니다.
- 정밀하게 정렬하려면 `.set` 파일의 `EEG.etc.acc`와 기록 시작 때의 sync 흔들기 구간을 맞추면 됩니다 (아직 안 함).
- **actigraph 시작 시각 − sessions.tsv 시작 시각** (전 세션 점검, 2026-11-24):
  - sub-019 ses-002: −0.98 h. ses-015, ses-016: +1.07 h, +1.02 h. 나머지는 ±0.07 h 이내입니다.
    - ses-002는 서머타임 시작(2019-03-31) 직후이고, ses-015·016은 서머타임 종료(2020-10-25) 직후입니다. 기기 시계를 서머타임에 맞추지 않은 게 원인일 가능성이 큽니다 (추정).
    - part b(ses-005~016)는 diary 시각이 곧 세션 시작 시각이라, 보정할 대상은 actigraph 쪽입니다. ses-015·016은 actigraph 시각에서 1 h를 빼면 됩니다.
  - sub-020 ses-004: −1.00 h. ses-005: +0.32 h, ses-011: +0.44 h, ses-013: +0.21 h, ses-014: −1.54 h. 이쪽은 서머타임과 무관해 보입니다. sync 구간이나 움직임 기반으로 개별 확인이 필요합니다.
- **20명 label 밤(ses-001~004) 80박 점검** (2026-11-28, 서버 `summary_eesm19.csv`):
  - **1 h 보정한 밤 6개**: sub-013 ses-004, sub-014 ses-004, sub-017 ses-002, sub-018 ses-004, sub-019 ses-002, sub-020 ses-004
    - 6박 모두 diary가 sessions.tsv보다 1 h 이르고, actigraph 시작도 sessions.tsv보다 1.00 h 안팎 이릅니다.
    - 독립된 두 근거가 일치하므로 sessions.tsv가 1 h 늦게 기록된 것으로 보고 +1 h 보정했습니다.
  - **분 단위로 어긋난 밤 3개 (보정 안 함)**:
    - sub-013 ses-001: diary가 sessions.tsv보다 7분 이르고, actigraph는 8분 이릅니다.
    - sub-015 ses-004: diary가 9분 이르고, actigraph는 10분 이릅니다.
    - sub-007 ses-003: diary와 sessions.tsv는 같은데 actigraph가 16분 먼저 시작했습니다. 시계를 먼저 찬 것일 수 있습니다.
    - 최대 약 20 epoch가 밀릴 수 있어서 sleep stage 정렬에는 영향이 있을 수 있습니다. router에는 영향이 작습니다. 정밀하게 맞추려면 EEG의 sync 구간이 필요합니다.
  - **label이 짧은 밤**: sub-005 ses-003은 1.8 h뿐이라 합성 하루에서 뺐습니다 (label 3 h 미만 제외 규칙).
  - 나머지 70박은 diary, sessions.tsv, actigraph 시작이 모두 6분 이내로 맞습니다.
- **sub-019 밤별 품질 문제**:
  - ses-013: 04:50에 측정이 중단됐고(diary "Stoppede måling"), actigraph는 31초만 기록돼 사용할 수 없습니다.
  - ses-015: 02:20에 본인이 장비를 껐습니다("Slukkede udstyret"). 기상 기록이 없어 잘린 밤으로 처리해야 합니다.
  - ses-005: diary의 Lights Out(22:30)이 기록 시작(22:50)보다 앞서는 기입 오류가 있습니다.
- sub-019 요약: `eesm19/_analysis/sub019_summary.py`, `sub019_nights.csv`, `sub019_hypnograms.json`, `sub019_overview.png`
  - 22세 남성. PSG 4박의 TST는 5.4–6.4 h, SE는 88–95%, N3는 18–22%입니다.
  - N3가 밤 앞쪽에 몰리고 REM이 새벽으로 갈수록 길어지는 모양이라, 추정 매핑(2=REM, 5=N3)을 뒷받침합니다.
- comfort 설문 값은 1부터 시작하는 index입니다 (`task-comfort_beh.json`의 levels 순서).
- 채점자 간 일치도는 5-class 기준 accuracy 0.88, kappa 0.84입니다.

### BID Sleep (PhysioNet, UMass Lowell IRB)
- 47명, 253박, 1,819 h. 자택에서 최대 7일 연속 기록했습니다. 라이선스는 ODC-By입니다.
- `BidslabXX/<night>/motion.csv`: Timestamp(Unix s), x, y, z (g), 약 50 Hz
- `BidslabXX/<night>/hr.csv`: 헤더가 없는 timestamp, bpm, 약 0.2 Hz
- `labels.mat`: `recStart`, `dreem_label`, `expert_label`
  - `recStart`는 **미국 동부 시간 문자열**이라 Unix time으로 바꿀 때 서머타임을 고려해야 합니다.
  - 코드: 0=W, 1=N1, 2=N2, 3=N3, 4=REM, 5=unknown
  - epoch k의 구간은 `[recStart + 30(k−1), recStart + 30k)`입니다.
- **raw EEG는 없습니다.** label만 Dreem 2 EEG headband 기반이고, 전문가 1명이 수정했습니다.
- Dreem 자동 label과 expert label의 일치율은 약 82%입니다. 2박은 두 label의 길이가 다릅니다.

### MIMIC-BP (Sanches et al., Sci Data 2024)
- ICU 환자 1,524명, 381 h입니다.
- `npy/{pid}_{abp,ecg,ppg,resp}.npy`의 shape은 (30, 3750)이고, 125 Hz × 30 s 세그먼트 30개입니다. 연속 기록이 아닙니다.
- `{pid}_labels.npy`의 shape은 (30, 2)이고 SBP/DBP입니다. 평균 113/58 mmHg입니다.
- 환자 단위 split은 train/val/test = 1,100/195/229명이고, 각 txt 파일에 Python list 문자열로 들어 있습니다.
- 전처리가 전혀 안 된 raw 데이터입니다. PPG는 손가락에서 쟀습니다 (손목 PPG와 domain gap 있음).

### Sleep label 공통 매핑
| 공통 | EESM19 | BID |
|---|---|---|
| W | 1 | 0 |
| N1 | 3 | 1 |
| N2 | 4 | 2 |
| N3 | 5 | 3 |
| REM | 2 | 4 |
| 제외 | 7 | 5 |

## 4. 지금까지 한 모델링: EESM19 IMU-only sleep staging baseline

- 코드 위치: `eesm19/_analysis/sleep_baseline/`. README에 실행 순서가 있고, `EESM19_ROOT` 기본값 `../..`가 eesm19 폴더를 가리킵니다.
  - `load.py`: npz cache 생성
  - `features.py`: 1 h 보정 + epoch feature
  - `train_tabular.py`: threshold, logreg, LightGBM
  - `train_seq.py`: BiGRU
  - `make_figure.py`: 결과 그림
- Feature: 30 s epoch별 |acc| 통계, 축별 std, jerk, arm angle 변화(van Hees), 주파수 대역 비율, light, temp. 여기에 night 단위 정규화, 2.5–20분 rolling, 직전·직후 움직임까지의 거리를 더했습니다.
- 평가: LOSO (sub-019 ↔ sub-020), 정답은 scorer1, code 7 제외
- 결과 (Cohen's kappa):

| task | LightGBM | BiGRU | 채점자 간 ceiling |
|---|---|---|---|
| W/S | 0.74 | 0.73 | 0.97 |
| W/NREM/REM | 0.46 | 0.41 | 0.94 |
| W/Light/Deep/REM | 0.45 | 0.42 | 0.86 |
| 5-class | 0.41 | 0.37 | 0.84 |

- 해석:
  - Wake는 recall 0.77로 잘 잡힙니다.
  - REM은 42%가 N2로 오분류됩니다. 움직임만으로는 REM을 구분하기 어려워서 HR이나 EEG가 필요합니다.
  - 가장 중요한 feature는 `rel_pos`(밤 안에서의 상대 위치)인데, 밤 전체 길이를 알아야 해서 offline에서만 쓸 수 있습니다. 시간 feature를 빼면 5-class kappa가 0.36으로 떨어집니다.
  - 데이터가 8박뿐이라 BiGRU가 LightGBM을 넘지 못했습니다.

## 5. 연구 주제 후보와 상태

| # | 주제 | 상태 / 메모 |
|---|---|---|
| 1 | Wearable IMU foundation model (BID, EESM19, WESAD, RealWorld 손목 IMU로 SSL) | 미착수. fs와 단위 통일 필요 |
| 2 | MIMIC-BP PPG pretraining → WESAD stress transfer | 미착수. 손가락과 손목 PPG의 domain gap |
| 3 | Motion artifact–robust PPG | 미착수. WESAD에는 깨끗한 정답 PPG가 없음 |
| 4 | EEG teacher → IMU student distillation | EESM19로만 가능 (BID에는 raw EEG 없음). baseline 완료, EESM19 추가 다운로드 필요 |
| 5 | Missing-modality robust model | 미착수 |
| 6 | Continual learning across wearable tasks | 미착수. 사용자의 기존 CL 연구와 연결됨 |
| 7 | Sensor position/device generalization | 미착수 |
| 8 | Activity-aware stress detection | 재검토 필요. WESAD가 대부분 앉은 자세라 검증이 어려움 |
| **9** | **24h pipeline + task routing** | **진행하기로 함 (아래 계획)** |
| 10 | Energy-aware adaptive sensing | 미착수. 센서 전력은 datasheet 값으로 가정해야 함 |
| new | BID → EESM19 cross-dataset IMU(+HR) sleep staging | 바로 착수 가능. 9번의 sleep expert로 재사용 |

## 6. 9번 진행 계획 (다음 작업)

**구조**: 항상 켜진 tiny IMU router가 10 s window마다 context를 `sleep` / `sedentary-awake` / `active` 중 하나로 분류합니다. 그 결과에 따라 expert를 호출합니다.
- `sleep` → sleep expert (IMU+HR, BID로 학습, EESM19로 검증)
- `active` → activity expert (RealWorld forearm IMU)
- `sedentary-awake` → stress expert (WESAD wrist BVP+EDA+ACC). 이때만 PPG/EDA를 켭니다.

**데이터 (합성 하루)**
- 손목/forearm IMU만 쓰고, 32 Hz와 g 단위로 맞추고, 10 s window로 자릅니다.
  - RealWorld는 ÷9.81, WESAD wrist ACC는 ÷64
- 낮은 RealWorld activity 블록과 WESAD 세션을 섞고, 밤은 BID 6–8 h를 붙입니다.
- router label은 원본 label에서 자동으로 만듭니다.
  - sleep stage(N1–N3, REM) → `sleep`
  - walking, running, climbing, jumping → `active`
  - sitting, standing, lying과 WESAD 전체 → `sedentary-awake`
- 각 데이터셋 안에서 subject 단위로 train/val/test(약 60/20/20)를 나눕니다. EESM19는 전부 external test이고 학습·선정에 쓰지 않습니다 (팀 규칙, 2026-12-05 반영).

**단계**
1. 데이터 통일 모듈과 합성 하루 생성기 — 완료 (`code/exp9/README.md`, 2026-11-28). **다음은 2번**
2. expert 3개 학습 (sleep은 위 baseline을 BID로 확장)
3. 기준선 3개: always-on (모든 expert 상시 실행), oracle routing (정답 context), learned router
4. router: tiny CNN + HMM/hysteresis smoothing + confidence fallback
5. cost: expert별 MACs (fvcore/ptflops), 센서 켜진 비율. 정확도 vs 비용 Pareto curve
6. ablation: router 크기, window 길이, smoothing 유무
7. (선택) 1번의 IMU encoder를 공유 backbone으로 쓰고, cost-aware loss(task + λ·cost)로 학습

**Router granularity 비교 실험 (사용자 결정: 두 방식 모두 실험)**

원칙: router class는 label 개수가 아니라 "routing 행동이 달라지는 지점"으로 나눕니다.

- **조건 A, 3-class**: `sleep` / `sedentary-awake` / `active` (위 정의와 같음)
- **조건 B, 6-class + cascade**:

| Context | label 출처 | routing 행동 |
|---|---|---|
| sleep | BID·EESM19 N1–N3, REM | sleep expert만, IMU 저속 + HR 0.2 Hz |
| lying-awake | BID·EESM19 침대 안 W epoch (lights out ~ got up), RealWorld lying | sleep expert 유지 + HR 빈도 올림 |
| upright-still | RealWorld sitting·standing, WESAD 전체 | stress expert, PPG/EDA 켬 |
| locomotion | RealWorld walking, climbingup, climbingdown | activity expert, PPG 끔 |
| vigorous | RealWorld running, jumping | activity expert (+HR 선택) |
| uncertain | 학습 class 아님. confidence가 threshold 미만일 때 | 직전 상태 유지 + 재판단 |

  - cascade 구조:
    - 1단계: 저속 IMU(5–10 Hz)로 누움 / 직립 정지 / 움직임 3갈래를 판단합니다.
    - 2단계: 필요할 때만 32 Hz로 올려서 세부 class를 판단합니다.
    - router 자체의 비용도 Pareto curve에 포함합니다.
  - 나누지 않는 것:
    - sitting vs standing: 손목으로 구분이 어렵고 행동이 같습니다.
    - 수면 단계: sleep expert의 일입니다.
    - stress 여부: stress expert의 일입니다.
- **비교 지표**:
  - router accuracy
  - 오류 비용 행렬(cost-sensitive confusion) 기반 총 손실. 예: sleep을 upright-still로 착각하면 PPG/EDA를 낭비하고, upright-still을 locomotion으로 착각하면 stress 측정을 놓칩니다.
  - downstream task 성능
  - MACs와 센서 켜진 비율

**함정**
- **Dataset shortcut**: router가 context가 아니라 기기 차이를 학습할 수 있습니다. 데이터셋을 맞히는 probe로 확인하고, 기기별 정규화, augmentation, 데이터셋 holdout으로 대응합니다.
  - 6-class에서는 위험이 더 큽니다. locomotion과 vigorous는 RealWorld에만 있기 때문입니다.
  - 손목 IMU가 있는 HAR 데이터셋(예: PAMAP2, WISDM smartwatch. 사용 가능 여부 확인 필요)을 추가해서, class마다 출처를 2곳 이상으로 만드는 것을 검토합니다.
- **시간대 feature 누출**: 합성 하루에서는 밤이 항상 BID라서, 시각을 입력에 넣으면 안 됩니다. 넣으려면 합성할 때 시각을 무작위로 섞어야 합니다.
- **non-wear (시계를 벗은 상태)**: label이 있는 데이터가 없어서 limitation으로 둡니다.
- **합성 데이터 한계**: 구간마다 사람이 다르고 전환이 갑작스러워서, "simulation 기반 feasibility study"로 서술합니다.
- **WESAD 한계**: 움직이면서 받는 stress는 다룰 수 없습니다.

## 7. 남은 확인 사항
- sub-020 part b의 actigraph 시각 오차 (3절 참고)
- EESM19 sleep code의 실제 의미 (논문으로 확인)
- 스프레드시트 `개요` 시트의 WESAD 수정 (D2를 12.9 h로, wrist ACC 단위를 1/64 g로)이 아직 반영되지 않았습니다. 사용자 승인 대기 중입니다.
