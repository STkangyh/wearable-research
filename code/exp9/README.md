# 9번: 24h pipeline + task routing — 1단계 데이터

원본 4종을 한 포맷으로 통일하고, 합성 하루를 만들어 router 학습용 10 s window를 뽑습니다. 설계는 HANDOFF.md 6절을 따릅니다.

## 실행 순서

```bash
cd code/exp9
python unify.py      # 원본 → 통일 포맷. Mac 10 core 기준 약 10분, 결과 약 2 GB
python synth.py      # split과 합성 하루 레시피 (JSON, 데이터 복사 없음). 팀 split 파일이 있으면 --split-file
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
- **split (팀 규칙, 2026-12-05부터)**: subject 단위로 나누고, 밤 1개당 하루 1개를 만듭니다.
  - BID, RealWorld, WESAD는 train / val / test 약 60/20/20입니다. val과 test는 각각 `round(0.2 n)`명입니다 (BID 29/9/9, RealWorld·WESAD 9/3/3).
  - **EESM19는 20명 전부 external test입니다.** 학습, 모델 선정, 전처리 선정에 쓰지 않습니다.
  - 모델·전처리 선정은 val로만 하고, test와 `test_eesm19`는 선정이 끝난 설정의 최종 평가에만 씁니다.
  - 팀 공용 split 파일이 있으면 `python synth.py --split-file <csv 또는 json>`으로 그대로 씁니다. CSV는 `dataset, subject, split` 열이고, split 이름은 `train / val / test / external_test`입니다. 파일이 없으면 seed 42로 같은 인원 수의 split을 직접 만듭니다. 이때 누가 어느 split에 들어가는지는 팀 파일과 다를 수 있습니다.
  - 각 split의 밤은 같은 split의 BID입니다. `test_eesm19`는 EESM19 전원의 밤에 test subject의 낮을 붙입니다.
  - label이 3 h 미만인 밤은 뺍니다 (`--min-night-labeled-h`).

Mac `data/`(EESM19 2명) 기준 결과입니다. 서버(EESM19 20명)에서는 `test_eesm19`가 약 80박으로 늘어납니다.

| split | 하루 | 시간 | window |
|---|---|---|---|
| train | 148 | 1,549 h | 558k |
| val | 50 | 526 h | 189k |
| test | 48 | 509 h | 183k |
| test_eesm19 | 8 | 87 h | 31k |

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

같은 context 안에서 window만 보고 데이터셋을 맞힐 수 있는지 봅니다. feature를 뽑아 LightGBM으로 학습하고, train subject로 학습해 val subject로 평가합니다. 같은 전처리로 router 조건 A도 학습해서, 완화책이 context 성능을 얼마나 깎는지 같이 봅니다.

```bash
python probe.py                  # 조건별 최대 20,000 window, train → val. 결과: $DERIVED_ROOT/probe/probe_results_val.csv
python probe.py --cap 5000       # 빠르게 (Mac 약 3분)
python probe.py --eval test      # 최종 보고용. 전처리 선정이 끝난 뒤에만
python probe.py --diag-eesm19    # 진단용: BID vs EESM19 수면 과제 추가 (선정에 쓰지 않음)
```

- 기본 과제는 upright(RealWorld vs WESAD)와 lying-awake(RealWorld lying vs BID W)입니다. EESM19는 external test 전용이라 lying-awake에서도 뺐습니다.
- BID vs EESM19 수면 과제는 `--diag-eesm19`로만 켭니다. 켜면 EESM19 subject를 반으로 나눠, 반은 probe 학습에, 반은 평가에 씁니다. 이 값으로 전처리를 고르면 EESM19가 선정에 새어 들어가니 참고로만 봅니다. 수면 쪽 기기 일반화는 최종적으로 router의 `test_eesm19` 점수로 확인합니다.

아래 표는 **이전 split**(75/25, EESM19 일부가 train, test로 평가) 기준 서버 결과입니다. 새 split으로 다시 재야 합니다.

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
  - 수면 쪽 기기 일반화는 BID 밤만으로 학습하고 `test_eesm19`로 평가해서 봅니다 (새 split에서는 이것이 기본입니다).
  - CNN router에서는 domain-adversarial loss를 비교합니다.
  - 장기적으로는 HAR 데이터셋을 추가해 class마다 출처를 2곳 이상으로 만듭니다.

## 3. Router 학습 (`router.py`, `r0.py`)

| 이름 | 구조 | params | window당 MACs |
|---|---|---|---|
| R0 | feature 14–26개 + LightGBM (`r0.py`, 별도 프로세스) | 트리 300개 | 무시할 수준 |
| R1 | tiny 1D-CNN | 15k | 0.6M |
| R2 | ResNet1D (kernel 5, 8 block) | 320k | 6.9M |
| R3 | R1 encoder + causal GRU(64) | 40k | 0.6M |
| R4 | R2 encoder + causal GRU(64) | 355k | 7.0M |

- **전처리 (`--prep`)**: `raw`(원본 3축), `nmag`(noise 0.01 g + \|acc\|), `rot`(noise 0.01 g + 3축, 학습 때 random rotation)
- **holdout (`--holdout`)**: `wesad`면 WESAD window의 label을 학습에서 숨겨서, sedentary를 RealWorld로만 배웁니다. EESM19는 처음부터 학습에 없으므로 holdout이 필요 없습니다.
- **smoothing**: 평가 때 causal하게만 적용합니다. `hmm`(train 전이행렬로 forward filtering)과 `hyst`(30 s 연속일 때만 전환)이고, `switches_per_h`로 깜빡임도 같이 봅니다.
- **validation**: val subject의 합성 하루로 epoch, 모델, 전처리를 고릅니다. 기본 출력은 val 점수뿐이고, `--final`을 줄 때만 test와 `test_eesm19`를 계산합니다.
- **결과**: `router/results.csv`에 실행마다 행이 추가됩니다. 출처별 정확도(`acc_<dataset>`)도 들어 있어서, holdout 출처에서만 크게 떨어지면 shortcut으로 판단합니다.

```bash
python router.py                     # R0–R4 × raw,nmag,rot = 15 run, val 점수
python router.py --models R3 --prep nmag --final   # 선정한 설정만 test, test_eesm19까지
python router.py --quick             # 동작 확인 (Mac MPS, 약 5분. 숫자는 의미 없음)
```

Mac에서는 LightGBM과 torch를 한 프로세스에 올리면 OpenMP 충돌로 segfault가 나서 R0를 `r0.py`로 분리했습니다.

## 관련 pretrained 모델 (2026-11 조사)

| 모델 | 입력 | 공개 | 9번과의 관계 |
|---|---|---|---|
| [ssl-wearables](https://github.com/OxWearables/ssl-wearables) `harnet10` (Oxford, UK Biobank 70만 person-day SSL) | 손목 3축, 30 Hz × 10 s, g | 가중치 공개, `torch.hub` | **router encoder 후보로 가장 잘 맞음.** 우리 window(32 Hz × 10 s)를 30 Hz로 바꾸면 그대로 들어감. ResNet이라 R2보다 큼. 상업 이용은 별도 license |
| [asleep](https://github.com/OxWearables/asleep) (Oxford) | 손목 가속도, 30 s epoch | pip 패키지, 가중치 자동 다운로드 | sleep expert 비교 기준선 (W/REM/NREM). PSG 1,448박으로 학습 |
| [Sensori](https://github.com/OxWearables/Sensori) (Oxford, 2026-08) | 손목 3축, 10 Hz, 하루 단위 (2880, 300, 3) | 가중치 공개 ([HF](https://huggingface.co/light156/Sensori)) | 24시간 맥락 encoder. 하루 단위라 실시간 router보다는 하루 요약 feature에 가까움 |
| [PaPaGei](https://github.com/Nokia-Bell-Labs/papagei-foundation-model) (Nokia Bell Labs, ICLR 2025) | PPG | 가중치 공개 (Zenodo) | stress expert의 BVP encoder 후보. WESAD는 손목 E4 BVP라 맞춰 볼 만함 |
| [Inertia-1](https://arxiv.org/abs/2607.06617) (2026-07) | 가속도 | 코드 공개, 가중치 확인 안 됨 | 참고 |
| [OpenMHC](https://arxiv.org/abs/2607.16235) (2026) | 웨어러블 다중 신호 | Apple WBM·Google LSM-2 재구현 | 참고 |

선행 연구로는 [SELF-CARE](https://arxiv.org/abs/2303.08215) (IEEE IoT-J 2023)가 가장 가깝습니다. 가속도로 context를 판단해 stress 분류기 branch를 고르고, 성능과 에너지의 trade-off를 넣었습니다. 9번은 여기에 sleep과 activity를 더한 24시간 버전이고 router 크기와 shortcut을 다룹니다. 이 차이를 분명히 써야 합니다.
