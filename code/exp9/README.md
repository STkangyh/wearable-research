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
| `common.py` | 경로, 세부 label(`FINE`), router label 매핑(`ROUTER` A/B/S1), resampling |
| `unify.py` | 데이터셋별 loader. `unified/<dataset>/<subject>__<rec>.npz` + `summary_<dataset>.csv` |
| `synth.py` | subject 단위 split, 합성 하루 레시피, `Assembler`(레시피 → 신호) |
| `artifacts.py` | 기기 흔적 augmentation(numpy·torch)과 swap test 변환 |
| `windows.py` | 10 s window 배열, class 통계(`window_stats.csv`), 하루 그림 |
| `stage1.py`, `stage1_torch.py` | hierarchical router 1단(항상 켜진 단계) 후보 비교. torch 후보는 별도 프로세스 |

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

서버 결과입니다 (팀 split `subject_splits.csv`, train → val, 조건별 최대 20,000 window, 2026-12-05). 데이터셋 probe는 balanced accuracy로 0.5면 구분하지 못한다는 뜻이고, router는 macro F1입니다. 전체 12가지 변형은 `probe/probe_results_val.csv`에 있습니다. 출력 폴더는 `/data/wearable/derived/exp9_teamsplit`입니다 (이전 결과가 있는 `derived/exp9`는 그대로 둠).

| 전처리 | upright: RealWorld vs WESAD | lying-awake: RealWorld lying vs BID W | router A | (진단) sleep: BID vs EESM19 |
|---|---|---|---|---|
| 원본 | 1.000 | 0.883 | 0.996 | 0.998 |
| \|acc\| feature만 | 0.995 | **0.996** | 0.986 | 0.993 |
| 1/64 g 양자화 | 0.992 | 0.813 | 0.976 | 0.984 |
| 1/64 g 양자화 + \|acc\|만 | 0.918 | 0.878 | 0.950 | 0.959 |
| noise 0.01 g | 0.992 | 0.793 | 0.982 | 0.948 |
| noise 0.01 g + \|acc\|만 | 0.912 | 0.889 | 0.951 | 0.851 |
| noise 0.02 g + \|acc\|만 | 0.890 | 0.904 | 0.932 | 0.788 |

- **원본은 데이터셋을 거의 100% 구분합니다.** probe가 기댄 feature (원본, gain 상위)는 다음과 같습니다.
  - RealWorld vs WESAD: 값이 안 변한 비율 `dy_zero`·`dz_zero` 84% (E4의 1/64 g 양자화)
  - RealWorld lying vs BID W: 축 평균 `z_mean`·`y_mean`·`x_mean` 72% (기기를 차는 방향)
  - BID vs EESM19 (진단): 정지 상태의 sample 간 차이 `dz_median`·`dmag_median` 93% (noise floor)
- **router A도 양자화 흔적(`dy_zero`, `dz_zero`)에 gain의 29%를 씁니다.** "E4 = sedentary"를 배우고 있다는 뜻입니다.
- **3축 probe는 shortcut을 과소평가할 수 있습니다.** lying 과제에서 \|acc\|만 주면 0.883 → 0.996으로 오히려 올라갑니다. 3축을 주면 probe가 train subject의 축 평균에 맞춰 버리는데, 이 단서는 val subject로 잘 옮겨 가지 않습니다. 반대로 \|acc\|의 noise floor·양자화 단서는 사람이 바뀌어도 그대로 통합니다. CNN은 어느 단서든 찾을 수 있으므로, 3축 전처리를 평가할 때는 여러 feature 묶음 중 **가장 높은 probe 값**(worst case)을 봐야 합니다.
- **완화책을 다 써도 0.79–0.92가 남고, router F1은 4–6 point 떨어집니다.** noise는 noise floor 단서(BID vs EESM19)를, \|acc\|는 양자화 흔적이 남는 축별 단서(RealWorld vs WESAD)를 주로 줄입니다. 둘을 같이 써도 0.5 근처까지는 못 내려가므로 recording 단위 정규화(대역폭, 보정, noise floor 맞추기)를 더 넣어야 합니다. 남은 차이에는 사람, 환경, 프로토콜 차이도 섞여 있습니다. 특히 lying 과제는 낮에 지시받고 누운 것과 밤에 침대에서 깬 것이라 context 자체가 조금 다릅니다.
- 이전 split(75/25, EESM19 일부를 train에 사용, test로 평가)에서도 결론은 같았습니다 (원본 1.000 / 0.922 / 0.985, noise 0.01 + \|acc\| 0.849 / 0.773 / 0.921, 순서대로 upright / lying(BID·EESM19 W) / router A).
- **router 평가에 반영할 것**:
  - 전처리 기본값은 noise 0.01 g + \|acc\|입니다 (probe 0.85–0.91, router 0.951). CNN에서는 3축 + random rotation augmentation과 비교합니다.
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

- **전처리 (`--prep`)**: `raw`(원본 3축), `nmag`(noise 0.01 g + \|acc\|), `rot`(noise 0.01 g + 3축, 학습 때 random rotation), `art`(±2 g clip + 학습 때 기기 흔적 무작위 적용, 4절), `artn`(`art`에서 rotation만 뺌)
- **swap test**: 학습이 끝나면 val window의 흔적 하나만 바꿔 넣고 예측이 바뀐 비율(`flip`)을 잽니다. 결과는 `router/swap_<cond>.csv`입니다 (4절).
- **holdout (`--holdout`)**: `wesad`면 WESAD window의 label을 학습에서 숨겨서, sedentary를 RealWorld로만 배웁니다. EESM19는 처음부터 학습에 없으므로 holdout이 필요 없습니다.
- **smoothing**: 평가 때 causal하게만 적용합니다. `hmm`(train 전이행렬로 forward filtering)과 `hyst`(30 s 연속일 때만 전환)이고, `switches_per_h`로 깜빡임도 같이 봅니다.
- **validation**: val subject의 합성 하루로 epoch, 모델, 전처리를 고릅니다. 기본 출력은 val 점수뿐이고, `--final`을 줄 때만 test와 `test_eesm19`를 계산합니다.
- **결과**: `router/results.csv`에 실행마다 행이 추가됩니다. 출처별 정확도(`acc_<dataset>`)도 들어 있어서, holdout 출처에서만 크게 떨어지면 shortcut으로 판단합니다.

```bash
python router.py                     # R0–R4 × raw,nmag,rot,art,artn = 25 run, val 점수 + swap test
python router.py --models R3 --prep nmag --final   # 선정한 설정만 test, test_eesm19까지
python router.py --quick             # 동작 확인 (Mac MPS, 약 5분. 숫자는 의미 없음)
```

Mac에서는 LightGBM과 torch를 한 프로세스에 올리면 OpenMP 충돌로 segfault가 나서 R0를 `r0.py`로 분리했습니다.

## 4. 기기 흔적 augmentation과 swap test (`artifacts.py`)

probe는 "데이터셋을 구분할 수 있는가"를 잽니다. 그런데 막고 싶은 것은 "router가 기기 흔적으로 class를 정하는가"입니다 (예: E4 양자화 = sedentary). 그래서 두 가지를 넣었습니다.

- **흔적 augmentation (`--prep art`, `artn`)**: 학습 때 기기 흔적을 class와 상관없이 무작위로 입힙니다. 흔적만으로는 class를 맞힐 수 없게 만드는 것이고, 원본 데이터는 바꾸지 않습니다.
- **swap test**: val window의 흔적 하나만 바꿔 넣고 예측이 바뀐 비율(flip)을 봅니다. 사람의 움직임은 그대로이므로, 예측이 바뀌면 그 모델은 기기를 보고 판단한 것입니다.

**기기별 흔적** (Mac, train의 BID·RealWorld·WESAD 정지 window. EESM19는 external test라 측정에 쓰지 않음)

| 흔적 | RealWorld (폰) | WESAD (E4) | BID (Apple Watch) |
|---|---|---|---|
| 값이 그대로인 sample 비율 | 4% | 74% (1/64 g 격자) | 10% |
| noise floor (정지 \|차이\| 중앙값) | 0.0024 g | 0 (양자화) | 0.0010 g |
| 정지 \|acc\| 중앙값 (보정) | 1.014 g | 0.987 g | 1.000 g (0.997–1.007) |
| noise 중 8 Hz 이상 비율 (대역폭) | 0.08 (폰 내부 filter) | 0.22 | 0.20 |
| 최대 \|축\| | 2.28 g | 2.0 g (E4 상한) | 4.3 g |

**원본으로 학습한 router A(R0)의 swap test** (Mac, val F1 원래 0.979)

| 흔적만 바꿈 | F1 | flip | 가장 많이 바뀐 class |
|---|---|---|---|
| 1/64 g 양자화 | 0.523 | 37% | sleep 99.6% |
| gain +2.5% | 0.610 | 30% | sleep 89% |
| noise 0.003 g | 0.842 | 14% | sedentary 25% |
| 8 Hz low-pass | 0.888 | 9% | sedentary 27% |
| random rotation | 0.907 | 9% | active 14% |
| gain −2.5% | 0.958 | 3% | — |
| ±2 g clip | 0.979 | 0% | — |

- 원본 router는 "1/64 g 격자 = sedentary"와 "\|acc\| ≈ 1.000 g(BID 보정) = sleep"을 배웠습니다. 수면 window를 E4처럼 양자화하거나 gain을 2.5%만 올려도 sleep이 거의 다 sedentary로 바뀝니다.
- 학습 window의 50%를 무작위로 양자화하기만 해도 양자화 flip이 51%에서 3%로 줄고, val F1은 0.979에서 0.974로 0.5 point만 떨어졌습니다.

**`art`가 입히는 흔적** (실제 기기가 신호를 만드는 순서대로. 같은 시퀀스 안에서는 값을 고정)

| 순서 | 흔적 | 무작위 범위 |
|---|---|---|
| 1 | 방향 | random 3D rotation (`artn`은 생략) |
| 2 | 보정 gain | ×U(0.97, 1.03) |
| 3 | 대역폭 | 50% 확률로 FIR low-pass, cutoff 6/8/10/12/14 Hz |
| 4 | noise floor | σ ~ U(0, 0.004) g |
| 5 | 범위 | ±2 g clip (평가 때도 적용) |
| 6 | 양자화 | 50% 확률로 1/64 g |

sampling 밀도(BID 33–62 samples/s 불규칙)는 window가 이미 32 Hz로 바뀌어 있어서 여기서는 다루지 않습니다. 원본에서 따로 실험해야 합니다.

`--quick`(50 step) 확인에서 R0의 양자화 flip은 `raw` 0.63, `art` 0.06, `artn` 0.03이었습니다. CNN은 50 step으로는 흔적을 아직 배우지 못해서(raw도 양자화 flip 0) 서버 전체 학습으로 확인해야 합니다.

## 5. Hierarchical router 1단 후보 (`stage1.py`, `stage1_torch.py`)

1단은 항상 켜져 있는 단계입니다. \|acc\| 1채널만 보고 sleep / still / moving을 나눕니다(`ROUTER["S1"]`, 밤중 W는 still). still과 moving의 세부 구분은 2단(3축)이 맡습니다. 모든 후보는 학습 때 기기 흔적을 무작위로 입히고(방향 제외), 평가 때는 ±2 g clip만 합니다.

```bash
python stage1.py            # 전부 (torch 후보는 stage1_torch.py를 별도 프로세스로 먼저 실행)
python stage1.py --quick    # Mac 동작 확인
```

**Mac 결과** (자체 seed 42 split, train 148일 → val 50일, 8 epoch. 서버 팀 split 결과로 바꿀 예정)

| 후보 | 보는 범위 | 크기 | macro F1 (none / hmm) | sleep vs wake F1 | still recall | 전환/h (none) | swap flip 최대 |
|---|---|---|---|---|---|---|---|
| feat (LightGBM 300) | window 1개 | leaf 27.9k | 0.820 / 0.867 | 0.804 | 0.58 | 44.7 | 12.6% (lowpass8) |
| feat_small (LightGBM 20, leaf 8) | window 1개 | leaf 480 | 0.817 / 0.863 | 0.800 | 0.59 | 49.1 | 9.9% |
| MiniRocket | window 1개 | 덧셈 2.1M | 0.829 / 0.887 | 0.810 | 0.60 | 52.5 | 9.3% |
| R1 1ch CNN | window 1개 | 14k params, 0.55M MACs | 0.821 / 0.871 | 0.790 | 0.57 | 45.6 | 10.4% (lowpass8) |
| feat_ctx (+ 과거 5분) | 과거 5분 | leaf 27.9k | 0.906 / 0.912 | 0.910 | 0.80 | 13.2 | 5.6% |
| heur (depth 3 tree) | 과거 5분 | node 15개 | 0.877 / 0.883 | 0.898 | 0.78 | 10.7 | 1.1% |
| **R3 1ch CNN + GRU** | 하루 (causal) | 39k params, 0.58M MACs | **0.944** / 0.938 | **0.949** | **0.90** | **3.7** | 0.9% |

- **window 1개로는 sleep과 still을 못 나눕니다.** 10 s \|acc\|만 보는 후보 4개는 모델 종류와 크기에 상관없이 F1 0.82 근처, still recall 0.6 근처에서 멈춥니다. 과거 맥락을 넣으면 still recall이 0.8–0.92로 오르고 전환 수도 크게 줄어듭니다.
- **depth 3 tree(heur)가 비용 대비 가장 좋습니다.** 규칙은 "지금 mag_std > 0.167 g이면 대체로 moving, 아니면 지난 5분 중 정지 window 비율 > 0.865이면 sleep, 아니면 still"입니다. 흔적을 바꿔도 예측이 거의 바뀌지 않습니다(flip ≤ 1.1%).
- **R3가 정확도는 가장 높습니다.** 하루 전체를 GRU로 이어 봐서 HMM smoothing이 오히려 약간 손해입니다.
- **1채널 CNN 수정:** 처음에는 epoch마다 val F1이 0.22–0.94로 흔들렸습니다(서버 CUDA에서도 같음). \|acc\|의 1 g 직류 때문에 첫 BatchNorm의 eval-mode running stat이 조금만 어긋나도 sleep을 전혀 예측하지 않았고, 같은 이유로 gain ±2.5%에 R1 예측이 43% 바뀌었습니다(서버). 지금 `magart`는 window마다 \|acc\| 평균을 뺍니다. 표의 R1·R3는 수정 후 값입니다. epoch별 val F1이 R3 0.915→0.944로 꾸준히 오르고, gain flip은 R1 9.3% → 0.7%, R3 0.6% → 0.1%로 줄었습니다.
- window-only 후보의 swap flip은 아직 5–13%입니다. 흔적 augmentation만으로 완전히 끊기지는 않습니다.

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
