# 9번: 24h pipeline + task routing — 1단계 데이터

원본 4종을 한 포맷으로 통일하고, 합성 하루를 만들어 router 학습용 10 s window를 뽑습니다. 설계는 HANDOFF.md 6절을 따릅니다.

## 실행 순서

```bash
cd code/exp9
python unify.py      # 원본 → 통일 포맷. Mac 10 core 기준 약 10분, 결과 약 2 GB
python synth.py      # split과 합성 하루 레시피 (JSON, 데이터 복사 없음)
python windows.py --plot test_000   # window 파일 (약 1.9 GB) + 통계 + 하루 그림
```

경로는 환경 변수로 바꿉니다. 서버에서는 이렇게 실행합니다.

```bash
export DATA_ROOT=/data/wearable/raw DERIVED_ROOT=/data/wearable/derived/exp9
```

| 기본값 | Mac | 서버 |
|---|---|---|
| `DATA_ROOT` | 저장소 `data/` | `/data/wearable/raw` |
| `DERIVED_ROOT` | 저장소 `_derived/exp9` (git 제외) | `/data/wearable/derived/exp9` |

## 파일

| 파일 | 내용 |
|---|---|
| `common.py` | 경로, 세부 label(`FINE`), router label 매핑(`ROUTER` A/B), resampling |
| `unify.py` | 데이터셋별 loader. `unified/<dataset>/<subject>__<rec>.npz` + `summary_<dataset>.csv` |
| `synth.py` | subject 단위 split, 합성 하루 레시피, `Assembler`(레시피 → 신호) |
| `windows.py` | 10 s window 배열, class 통계(`window_stats.csv`), 하루 그림 |

## 통일 포맷

- **ACC**: 손목/forearm 3축, 32 Hz, g 단위. 축 방향은 원본 그대로입니다.
- **resampling**: low-pass 후 선형 보간합니다. 원본 sample 간격이 0.5 s보다 크거나 0 벡터(non-wear)인 구간은 `valid=False`입니다.

| 데이터셋 | 원본 | 변환 | 부가 신호 (`x_*`) |
|---|---|---|---|
| WESAD | E4 wrist ACC 32 Hz, 1/64 g | ÷64. label 700 Hz → 32 Hz | `bvp` 64 Hz, `eda` 4 Hz, `temp` 4 Hz |
| RealWorld | forearm 폰 ACC 50 Hz, m/s² | ÷9.81, 32 Hz. 중첩 zip은 part별 recording (`climbingup_2`) | |
| BID | motion ~50 Hz, g | 32 Hz. **label 구간 ±30분만 사용** | `hr` (초, bpm) |
| EESM19 | GENEActiv 100 Hz, g | 32 Hz. PSG label 있는 ses-001~004만. diary 기준 정수 시간 보정 (sub-019 ses-002, sub-020 ses-004는 +1 h). 보정 근거는 summary의 `offset_note`, `acti_minus_session_h` | |

## 세부 label → router label

| 세부 label | 조건 A (3-class) | 조건 B (5-class) |
|---|---|---|
| N1, N2, N3, REM | sleep | sleep |
| W (BID·EESM19 기록 중) | sleep | lying-awake |
| RealWorld lying | sedentary-awake | lying-awake |
| RealWorld sitting, standing / WESAD 전체 | sedentary-awake | upright-still |
| walking, climbingup, climbingdown | active | locomotion |
| running, jumping | active | vigorous |

- 조건 B의 6번째 class인 `uncertain`은 학습 class가 아닙니다 (confidence threshold로 처리).

## 합성 하루

- **구성**:
  - 낮 4 h: RealWorld bout 1–5분과 WESAD bout 3–10분을 50:50으로 섞습니다. 한 하루에는 RealWorld 1명, WESAD 1명만 씁니다.
  - 밤 6–8 h: BID의 label 시작부터 자릅니다.
- **split**: 데이터셋 4종 모두 subject 단위로 75/25로 나눕니다 (`seed=0`). 밤 1개당 하루 1개를 만듭니다.
  - train의 밤은 BID train과 EESM19 train입니다. sleep 출처를 두 기기로 만들어 dataset shortcut을 줄이려는 것입니다.
  - test의 밤은 BID test이고, `test_eesm19`는 EESM19 test subject의 밤입니다.
  - label이 3 h 미만인 밤은 뺍니다 (`--min-night-labeled-h`).

Mac `data/`(EESM19 2명) 기준 결과입니다. 서버에서 EESM19 20명을 받으면 EESM19 밤이 train 약 60박, `test_eesm19` 약 20박으로 늘어납니다.

| split | 하루 | 시간 | window |
|---|---|---|---|
| train | 183 (BID 179, EESM19 4) | 1,926 h | 693k |
| test | 67 | 709 h | 255k |
| test_eesm19 | 4 | 43 h | 15k |

class 비율은 조건 A 기준으로 sleep 60%, sedentary-awake 31%, active 7%입니다. 학습할 때 class-balanced sampling이 필요합니다.

![합성 하루 예시](day_train_000.png)

## 확인 결과와 주의점

- **단위 확인**: 데이터셋 4종 모두 |acc| median이 0.99–1.01 g입니다.
- **BID 시각 정렬**: motion 시작 − recStart는 median −24 s입니다. 몇몇 밤은 motion이 늦게 시작해서 그 앞 epoch는 invalid입니다.
- **BID 이상 기록**:
  - `Bidslab00/2` 등은 motion.csv 뒤에 label 없는 다른 날 기록이 붙어 있어서 잘라냈습니다.
  - `Bidslab42/3`은 valid sample이 없어서 빠졌습니다.
- **WESAD label 0 (transient)**: 11 h로 WESAD의 절반 가까이 됩니다. HANDOFF대로 `sedentary-awake`/`upright-still`에 넣었고, 빼려면 `common.ROUTER`에서 24를 지우면 됩니다.
- **수면 중 W 해석**: 수면 데이터의 W는 "침대 안에서 깨어 있음"으로 보고 조건 A에서 sleep에 넣었습니다. sleep expert가 W를 직접 판단하기 때문입니다.
- **Dataset shortcut 징후**: 그림에서 밤(BID) |acc| std 바닥이 약 0.001 g로, 낮(E4·폰)보다 낮습니다. 기기 noise floor 차이로 router가 데이터셋을 맞힐 수 있습니다. `dataset` 배열로 probe해서 확인합니다.
- **반복 사용**: 낮 원본이 RealWorld 18 h + WESAD 24 h밖에 안 돼서, train 낮 736 h는 같은 구간을 여러 번 재사용합니다. test는 subject가 겹치지 않습니다.

## 2. Dataset shortcut probe (`probe.py`)

같은 context 안에서 window만 보고 데이터셋을 맞힐 수 있는지 봅니다. feature를 뽑아 LightGBM으로 학습하고, train subject로 학습해 test subject로 평가합니다. 같은 전처리로 router 조건 A도 학습해서, 완화책이 context 성능을 얼마나 깎는지 같이 봅니다.

```bash
python probe.py              # 조건별 최대 20,000 window. 결과: $DERIVED_ROOT/probe/
python probe.py --cap 5000   # 빠르게 (Mac 약 3분)
```

서버(EESM19 20명, 조건별 최대 20,000 window) 결과입니다. 데이터셋 probe는 balanced accuracy로 0.5면 구분하지 못한다는 뜻이고, router는 macro F1입니다. 전체 12가지 변형은 `probe/probe_results.csv`에 있습니다.

| 전처리 | sleep: BID vs EESM19 | upright: RealWorld vs WESAD | lying-awake: RealWorld lying vs 수면 W | router A |
|---|---|---|---|---|
| 원본 | 0.999 | 1.000 | 0.922 | 0.985 |
| \|acc\| feature만 | 0.993 | 0.997 | 0.846 | 0.980 |
| 1/64 g 양자화 | 0.983 | 0.973 | 0.823 | 0.956 |
| 1/64 g 양자화 + \|acc\|만 | 0.959 | 0.843 | 0.699 | 0.925 |
| noise 0.01 g + \|acc\|만 | 0.860 | 0.849 | 0.773 | 0.921 |
| noise 0.02 g + \|acc\|만 | 0.805 | 0.826 | 0.778 | 0.901 |

- **원본은 데이터셋을 거의 100% 구분합니다.** probe가 기댄 feature는 다음과 같습니다.
  - BID vs EESM19: 정지 상태의 sample 간 차이 (noise floor)
  - RealWorld vs WESAD: 값이 안 변한 비율 (E4의 1/64 g 양자화)
  - lying: 축 평균 (기기를 차는 방향)
- **router A도 양자화 흔적(`dy_zero`, `dz_zero`)에 gain의 32%를 씁니다.** "E4 = sedentary"를 배우고 있다는 뜻입니다.
- **완화책을 다 써도 0.70–0.96이 남고, router F1은 6–8 point 떨어집니다.** noise와 양자화는 효과가 겹쳐서 같이 써도 더 나아지지 않습니다. 둘 다 \|acc\|만 쓸 때 효과가 커서, 축 방향 정보가 shortcut의 큰 부분입니다. 원본 router의 0.985에는 shortcut으로 부풀려진 몫이 들어 있습니다. 남은 차이에는 기기 말고도 사람, 환경, 프로토콜 차이가 섞여 있습니다. 특히 lying 과제는 낮에 지시받고 누운 것과 밤에 침대에서 깬 것이라 context 자체가 조금 다릅니다.
- **router 평가에 반영할 것**:
  - 전처리 기본값은 noise 0.01 g + \|acc\|입니다 (probe 0.77–0.86, router 0.921). CNN에서는 3축 + random rotation augmentation과 비교합니다.
  - 점수는 데이터셋 holdout으로도 봅니다. 예를 들어 BID 밤만으로 학습하고 `test_eesm19`로 평가합니다.
  - CNN router에서는 domain-adversarial loss를 비교합니다.
  - 장기적으로는 HAR 데이터셋을 추가해 class마다 출처를 2곳 이상으로 만듭니다.
