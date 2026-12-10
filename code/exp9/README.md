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
| `common.py` | 경로, 세부 label(`FINE`), router label 매핑(`ROUTER` A/B/S1/S2), resampling |
| `unify.py` | 데이터셋별 loader. `unified/<dataset>/<subject>__<rec>.npz` + `summary_<dataset>.csv` |
| `synth.py` | subject 단위 split, 합성 하루 레시피, `Assembler`(레시피 → 신호) |
| `artifacts.py` | 기기 흔적 augmentation(numpy·torch)과 swap test 변환 |
| `windows.py` | 10 s window 배열, class 통계(`window_stats.csv`), 하루 그림 |
| `stage1.py`, `stage1_torch.py` | hierarchical router 1단(항상 켜진 단계) 후보 비교. torch 후보는 별도 프로세스 |
| `stage2.py`, `stage2_torch.py` | hierarchical router 2단(깨어 있을 때 3축) 후보 비교 |
| `stage2_heads.py` | 2단을 still head·moving head로 따로 학습 (still은 RealWorld만 학습한 버전 포함), 1단과 연결 |
| `axes.py`, `stage2_axes.py`, `stage2_axes_rep.py` | 기기별 축·부호 맞추기, still head의 기기 간 전이 실험 (`_rep`: subject 재분할 20회 반복) |
| `router_followup/` | 12-06 서버 노트북 7개(출력 제거)와 요약 CSV. 연결 검증, 구조 비교, HR, 최종 R3 평가, EESM19 방향 (7절) |
| `check_v1.py` | v1(최종 R3) 지표 검산: WESAD moving 경계, BID 오류 몫, subject 단위 bootstrap CI (7-8) |
| `v1_figures.py`, `v1_figures/` | v1 보고서용 figure 4개: 합성 하루 timeline, test 오류 분해, BID subject별 recall, 밤 시간·W 종류별 wake recall (7-9) |
| `team_split/` | 서버 팀 split (`subject_splits.csv`, seed 42) |
| `eesm19_axis_recheck.py` | EESM19 걷기 기준 방향을 X / Y / Z 축으로 다시 판정 (7-6) |
| `expert_eval.py`, `expert_eval_results/` | v1 router 뒤에 expert를 붙인 downstream 성능과 비용 (always-on / oracle / R3), 결과 CSV (8절) |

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

**서버 결과** (팀 split, train 149일 → val 49일, 8 epoch, 1채널 CNN은 수정 후)

| 후보 | 보는 범위 | 크기 | macro F1 (none / hmm) | sleep vs wake F1 | still recall | 전환/h (none) | swap flip 최대 |
|---|---|---|---|---|---|---|---|
| feat (LightGBM 300) | window 1개 | leaf 27.9k | 0.855 / 0.898 | 0.832 | 0.65 | 40.4 | 9.0% (gain −2.5%) |
| feat_small (LightGBM 20, leaf 8) | window 1개 | leaf 480 | 0.848 / 0.895 | 0.825 | 0.66 | 44.6 | 6.2% (lowpass8) |
| MiniRocket | window 1개 | 덧셈 2.1M | 0.859 / 0.908 | 0.831 | 0.65 | 44.7 | 8.3% (q64) |
| R1 1ch CNN | window 1개 | 14k params, 0.55M MACs | 0.858 / 0.903 | 0.823 | 0.63 | 38.6 | 8.6% (lowpass8) |
| feat_ctx (+ 과거 5분) | 과거 5분 | leaf 27.9k | 0.922 / 0.924 | 0.918 | 0.83 | 12.9 | 4.6% |
| heur (depth 3 tree) | 과거 5분 | node 15개 | 0.889 / 0.892 | 0.902 | 0.81 | 11.1 | 1.0% |
| **R3 1ch CNN + GRU** | 하루 (causal) | 39k params, 0.58M MACs | **0.944** / 0.933 | **0.935** | **0.91** | **4.0** | 1.3% (q64) |

Mac(자체 seed 42 split, val 50일)에서도 순위는 같았습니다 (R3 0.944, feat_ctx 0.906, heur 0.877, window 1개 후보 0.82 근처).

- **window 1개로는 sleep과 still을 못 나눕니다.** 10 s \|acc\|만 보는 후보 4개는 모델 종류와 크기(leaf 480부터 0.55M MACs까지)에 상관없이 F1 0.85 근처, still recall 0.63–0.66에서 멈춥니다. 과거 맥락을 넣으면 still recall이 0.81–0.91로 오르고 전환 수도 크게 줄어듭니다.
- **depth 3 tree(heur)가 비용 대비 가장 좋습니다.** 규칙은 "지금 mag_std > 0.170 g이면 대체로 moving, 아니면 지난 5분 중 정지 window 비율 > 0.864이면 sleep, 아니면 still"입니다(서버. Mac도 거의 같은 값). 흔적을 바꿔도 예측이 거의 바뀌지 않습니다(flip ≤ 1.0%).
- **R3가 정확도는 가장 높습니다.** 하루 전체를 GRU로 이어 봐서 HMM smoothing이 오히려 약간 손해입니다.
- **1채널 CNN 수정:** 처음에는 epoch마다 val F1이 0.22–0.94로 흔들렸습니다(Mac MPS, 서버 CUDA 모두). \|acc\|의 1 g 직류 때문에 첫 BatchNorm의 eval-mode running stat이 조금만 어긋나도 sleep을 전혀 예측하지 않았고, 같은 이유로 gain ±2.5%에 R1 예측이 43–44% 바뀌었습니다. 지금 `magart`는 window마다 \|acc\| 평균을 뺍니다. 서버에서 수정 후 R1의 gain flip은 43–44% → 0.4–0.5%, R3는 0.8–1.8% → 0.1%로 줄었고, R3 F1은 0.944로 같습니다.
- **남은 병목은 BID 밤중 W와 sleep입니다.** 데이터셋별 정확도(서버, 수정 전 R3 포함)는 RealWorld·WESAD가 맥락을 보면 0.92–0.99까지 오르지만, BID는 모든 후보가 0.88–0.90에서 멈춥니다. 깨어 누워 있는 것과 자는 것은 \|acc\|만으로 구분이 어렵습니다(actigraphy의 sleep/wake 한계).
- window 1개 후보의 swap flip은 아직 6–9%입니다(8 Hz low-pass를 걸면 still이, 양자화를 걸면 sleep이 주로 바뀜). 흔적 augmentation만으로 완전히 끊기지는 않습니다.

## 6. Hierarchical router 2단 후보 (`stage2.py`, `stage2_torch.py`)

2단은 깨어 있을 때만 켜지는 3축 단계입니다. still이면 lying / upright, moving이면 locomotion / vigorous를 나눕니다(`ROUTER["S2"]`). 학습 때 흔적 augmentation은 방향을 건드리지 않는 `artn`을 씁니다(자세가 곧 lying/upright 정보라서). `R3@art`만 방향까지 무작위로 돌린 대조군입니다.

**still branch는 데이터셋과 거의 겹칩니다.** val에서 lying의 80%가 BID 밤중 W이고, upright의 90%가 WESAD입니다. 그래서 전체 lying vs upright 정확도(`still_bacc`)는 기기를 보고 맞혀도 높게 나옵니다. 같은 기기 안에서 비교할 수 있는 RealWorld lying vs sitting·standing(`rw_still_bacc`, 서버 val 7,862 window)을 핵심 지표로 봅니다.

```bash
python stage2.py            # 전부 (torch 후보는 stage2_torch.py를 별도 프로세스로 먼저 실행). 1단 R3 결과가 있으면 연결 점수도
python stage2.py --quick    # Mac 동작 확인
```

**서버 결과** (팀 split, train 149일 → val 49일, 8 epoch. 깨어 있는 window 83,288개 기준)

| 후보 | 보는 범위 | 크기 | 4-class F1 | still bacc | **같은 기기 안 still bacc** (Mac) | moving bacc | 1단 R3와 연결한 5-class F1 (1단 정답일 때) |
|---|---|---|---|---|---|---|---|
| feat3 (LightGBM 300) | window 1개 | leaf 37k | 0.905 | 0.903 | 0.737 (0.771) | 0.995 | 0.862 (0.939) |
| **feat3_ctx** (+ 과거 5분) | 과거 5분 | leaf 37k | **0.915** | **0.913** | **0.777** (0.789) | 0.995 | **0.866** (0.944) |
| R1 TinyCNN | window 1개 | 15k, 0.59M MACs | 0.839 | 0.799 | 0.499 (0.746) | 0.997 | 0.826 (0.898) |
| R3 TinyCNN + GRU | 하루 | 40k, 0.61M MACs | 0.904 | 0.871 | 0.446 (0.663) | 0.997 | 0.857 (0.941) |
| R3s TinyCNN + SSM | 하루 | 27k, 0.60M MACs | 0.875 | 0.830 | 0.390 (0.594) | 0.996 | 0.836 (0.910) |
| B1 μBi-ConvLSTM | window 1개 | 6k, 0.47M MACs | 0.863 | 0.811 | 0.494 (0.653) | 0.986 | 0.833 (0.906) |
| B3 μBi-ConvLSTM + GRU | 하루 | 25k, 0.49M MACs | 0.904 | 0.862 | 0.431 (0.542) | 0.995 | 0.853 (0.938) |
| R3@art (방향도 무작위) | 하루 | 40k, 0.61M MACs | 0.848 | 0.732 | 0.523 (0.526) | 0.997 | 0.807 (0.896) |

- **신경망 still branch는 같은 기기 안에서 우연(0.5) 이하입니다.** R3 0.446, R3s 0.390, B3 0.431로, RealWorld 안에서는 lying과 upright를 거꾸로 맞히는 경향까지 있습니다. 자세 대신 기기를 보고 판단하는 것으로 보입니다(lying 학습 데이터의 80%가 BID 시계). 하루를 볼수록 더 나쁩니다(R1 0.50 → R3 0.45). Mac에서도 같은 경향이었고 서버에서 더 강했습니다.
- **같은 기기 안 값은 feature 모델만 0.74–0.78입니다.** 연결 5-class F1도 feat3_ctx가 0.866으로 가장 높습니다(R3 0.857).
- **신경망은 흔적 augmentation이 다루는 흔적에는 강합니다.** R3·B3의 gain·noise·양자화·low-pass flip은 0.5% 이하이고, feature 모델은 gain·noise에 4–6%입니다. 그런데도 같은 기기 안 자세 구분은 우연 수준이므로, augmentation이 다루지 않는 기기 차이(축 방향, 착용 위치)를 쓰는 것으로 보입니다.
- **moving branch는 서버 val에서 모두 0.986–0.997로 차이가 없습니다.** Mac에서 본 "방향을 무작위로 돌리면 moving이 좋아진다"(0.934 → 0.977)는 서버에서 재현되지 않았습니다. 다만 방향을 보존한 R3는 rotation swap에서 locomotion 예측의 89%가 바뀌고, R3@art는 0.5%만 바뀝니다. 착용 방향이 다른 기기로 옮길 때는 방향 무작위 쪽이 안전합니다.
- **encoder와 시간 모델 선택은 큰 차이를 내지 않습니다.** SSM은 GRU보다 낫지 않았고(학습도 6배 느림), μBi-ConvLSTM은 params가 적지만(6k vs 15k) 정확도도 낮습니다.
- **1단 오류의 비용**: 1단이 정답일 때 5-class F1 0.944(feat3_ctx)가 실제 1단 R3와 연결하면 0.866으로 떨어집니다. 대부분 BID 밤중 W와 sleep의 혼동입니다(5절).
- 3축 R3·R3s는 epoch마다 val F1이 0.73–0.90으로 흔들렸습니다(서버). 표는 val best epoch라 신경망 값이 낙관적일 수 있습니다.

### 6-1. branch별 head를 따로 학습 (`stage2_heads.py`)

still head(lying vs upright)는 방향을 보존하고, moving head(locomotion vs vigorous)는 방향을 무작위로 돌리거나 \|acc\|만 씁니다. still head는 RealWorld window만으로 학습한 버전(`_rw`, 같은 기기 안에서만 자세를 배우게)도 비교합니다.

```bash
python stage2_heads.py      # stage1.py, stage2.py를 먼저 돌려 두면 1단 연결 점수와 4-class 비교도 나옴
```

**서버 결과** (팀 split, val 49일. 괄호는 Mac 자체 split)

| still head | 학습 | 같은 기기 안 still bacc | RealWorld lying / upright recall | BID W → lying | WESAD → upright |
|---|---|---|---|---|---|
| still_feat (3축 feature) | 전체 | 0.756 (0.764) | 0.80 / 0.71 | 0.98 | 0.86 |
| **still_feat_rw** | RealWorld만 | **0.956** (0.832) | 0.99 / 0.92 | **0.62** | **0.47** |
| still_grav (중력 방향 + \|acc\| std, leaf 3.1k) | 전체 | 0.684 (0.764) | 0.62 / 0.75 | 0.94 | 0.83 |
| **still_grav_rw** | RealWorld만 | **0.937** (0.791) | 0.99 / 0.89 | 0.62 | 0.49 |
| R1 still | 전체 | 0.536 (0.759) | 0.30 / 0.77 | 0.92 | 0.78 |
| R1 still_rw | RealWorld만 | 0.703 (0.497) | 0.47 / 0.94 | 0.67 | 0.66 |
| R3 still | 전체 | 0.462 (0.643) | **0.01** / 0.91 | 0.94 | 0.96 |
| R3 still_rw | RealWorld만 | 0.799 (0.555) | 0.69 / 0.91 | 0.72 | 0.64 |

| moving head | 전처리 | moving bacc (Mac) | rotation flip |
|---|---|---|---|
| moving_mag (\|acc\| feature) | 방향 무관 | 0.995 (0.965) | 0.1% |
| R1 moving | 방향 보존 | 0.995 (0.943) | 38% |
| **R1 moving** | 방향 무작위 | **0.999** (**0.977**) | **0.2%** |
| R3 moving | 방향 무작위 | 0.998 (0.969) | 0.2% |

연결 5-class F1(1단 R3 + still head + moving head): 가장 좋은 조합(R3 still + 방향 무작위 moving) 0.865, 1단이 정답이면 0.954. 4-class 하나짜리는 feat3_ctx 0.866, R3 0.857(6절).

- **같은 기기 안에서는 lying vs upright가 풀리는 문제입니다.** RealWorld만으로 학습한 feature head는 같은 기기 안 0.956, 중력 방향 4개 값만 쓰는 작은 head도 0.937입니다. 자세 정보는 중력 방향에 충분히 들어 있습니다.
- **그런데 다른 기기로 옮겨지지 않습니다.** 같은 head가 BID W를 lying으로 0.62, WESAD를 upright로 0.47만 맞힙니다. 폰(전완)에서 배운 "lying의 중력 방향"이 시계(손목)에서는 다른 축에 나타나기 때문으로 보입니다. **still branch의 근본 문제는 모델이 아니라 기기마다 다른 축 방향과 착용 위치입니다.**
- **전체 데이터로 학습한 head는 기기를 배웁니다.** R3 still은 RealWorld lying의 1%만 lying으로 맞히면서(폰 = upright), BID·WESAD는 94–96% 맞힙니다.
- **연결 5-class F1은 still branch를 고르는 데 쓰면 안 됩니다.** val의 still window 대부분이 BID·WESAD라서, 기기를 배운 R3 still이 가장 높은 점수(0.865)를 받습니다. still head는 같은 기기 안 지표와 기기별 recall로 골라야 합니다.
- **moving head는 방향 무작위가 맞습니다.** 서버 val에서는 정확도가 모두 0.995 이상이라 차이가 작지만, 방향을 보존하면 회전에 예측의 38%가 바뀝니다(무작위는 0.2%). Mac에서는 정확도도 0.943 → 0.977로 올랐습니다.
- 신경망 head의 epoch 선택은 전체 val still window의 F1로 합니다. `_rw` head에는 맞지 않는 기준이라 참고만 하세요.

### 6-2. 기기별 축 맞추기 (`axes.py`, `stage2_axes.py`, `stage2_axes_rep.py`)

6-1에서 RealWorld만으로 학습한 still head가 시계(BID, WESAD)로 옮겨지지 않은 원인이 기기마다 다른 축이라고 보고, 축을 맞춰 봤습니다.

**기기별 축** (문서 + train 정지 구간 중력 방향)

| 데이터셋 | 기기 | 전완 방향 | 값 부호 규칙 | 근거 |
|---|---|---|---|---|
| RealWorld | Android 폰 (전완) | x, +x = 손 쪽 | specific force (위 = +1 g) | 걷기·계단 x 평균 −0.90 |
| WESAD | Empatica E4 (손목) | x (+x = USB 단자 쪽) | specific force | subject마다 정지 x 평균이 +0.7 또는 −0.7 (15명 중 5명 반대) → 차는 방향이 사람마다 다름 |
| BID | Apple Watch (손목) | x (+x = crown 쪽, 왼손이면 손 쪽) | **반대** (화면이 위면 z = −1) | Apple 문서. 누운 자세 z 평균이 47명 중 45명 음수 |

축을 맞춘 뒤(BID에 −1) 전완 기울기 |gx| 중앙값이 기기와 상관없이 자세별로 비슷합니다. lying은 BID 0.38, RealWorld 0.36이고, upright는 RealWorld 0.61, WESAD 0.70입니다. 다만 분포가 많이 겹칩니다(lying 90 percentile 0.64–0.75, upright 10 percentile 0.11–0.29).

```bash
python stage2_axes.py       # LightGBM만, Mac 약 1분
```

**RealWorld만으로 학습 → 시계로 전이** (val still window. BID·WESAD를 학습에 안 썼으므로 그 recall이 진짜 전이. 서버 팀 split / Mac 자체 split)

| 변형 | 같은 기기 안 bacc | BID W → lying | WESAD → upright | cross (네 recall 평균) |
|---|---|---|---|---|
| base (원래 축) | 0.955 / 0.822 | 0.639 / 0.589 | 0.370 / 0.326 | 0.730 / 0.640 |
| canon (BID 부호만 맞춤) | 0.952 / 0.822 | **0.742 / 0.793** | 0.440 / 0.357 | 0.772 / 0.698 |
| canon_roll (부호 맞춤 + x 부호·x축 둘레 회전 무작위) | 0.696 / 0.828 | 0.604 / 0.492 | 0.744 / 0.803 | 0.685 / 0.738 |
| arm (부호·회전에 무관한 feature) | 0.787 / 0.840 | 0.580 / 0.517 | 0.741 / 0.814 | 0.724 / 0.753 |
| arm_stump (전완 기울기 하나) | 0.387 / 0.455 | 0.694 / 0.602 | 0.725 / 0.848 | 0.548 / 0.590 |
| canon2 (+ WESAD x를 손 쪽으로)* | 0.953 / 0.810 | 0.747 / 0.795 | 0.493 / 0.626 | 0.787 / **0.760** |
| canon2_xroll (+ x축 둘레 회전만 무작위)* | 0.925 / 0.660 | 0.652 / 0.699 | 0.664 / 0.653 | **0.792** / 0.668 |
| arm_signed (+ 부호 있는 전완 기울기)* | 0.926 / 0.677 | 0.589 / 0.640 | 0.717 / 0.757 | 0.789 / 0.688 |

\* WESAD 방향을 "앉아 있으면 손이 팔꿈치보다 낮다"는 가정으로 정했습니다. WESAD가 앉은 자세라는 것을 이용한 것이라 WESAD → upright 값에 순환 논리가 섞여 있습니다. E4 착용 방향 문서로 확인해야 합니다.

- **두 split에서 모두 같은 것**
  - 축을 맞추면 cross가 오릅니다(서버 0.730 → 0.79, Mac 0.640 → 0.76).
  - **Apple 부호만 맞춰도 BID W → lying이 오릅니다**(서버 0.64 → 0.74, Mac 0.59 → 0.79). 문서로 확인한 규칙이라 순환 논리가 없습니다. 누우면 손이 팔꿈치보다 높다는 전완 방향 부호에 자세 정보가 있습니다.
  - 부호를 버리는 변형(canon_roll, arm)은 WESAD를 올리고 BID를 내립니다. E4는 사람마다 차는 방향이 달라 부호를 쓸 수 없고, Apple·폰은 부호가 유용합니다.
- **split마다 다른 것**: 어느 변형이 가장 좋은지는 split마다 바뀝니다(canon2_xroll 서버 0.792, Mac 0.668. arm 서버 0.724, Mac 0.753). RealWorld train이 9명뿐이라 분산이 큽니다. 변형을 고르려면 seed·split을 여러 번 돌려야 합니다.
- **전체 데이터로 학습하면** 서버에서는 canon2가 같은 기기 안 0.855로 base(0.680)보다 크게 좋았지만, Mac에서는 반대였습니다(0.739 vs 0.770). 자세와 기기가 겹치는 데이터로 학습하는 한 결과가 불안정합니다.
- 가장 좋은 경우에도 BID W → lying 0.65–0.80, WESAD → upright 0.5–0.8 수준이라, 손목 가속도만으로 lying/upright를 router 결정에 쓰기에는 아직 불안정합니다. 전완 기울기 분포가 자세끼리 많이 겹치고, BID W에는 침대에 앉아 있는 시간도 섞여 있을 수 있습니다.

**반복 실험** (`stage2_axes_rep.py`). split 하나로는 순위가 흔들려서 train+val subject를 합친 뒤 20번 다시 나눴습니다. 매번 RealWorld 12명 중 3명, BID·WESAD 약 1/4을 평가로 뺍니다. test와 EESM19는 쓰지 않았습니다. 서버(팀 split)와 Mac(자체 split)은 test로 빠진 subject가 달라서 합친 RealWorld 구성이 다릅니다. Mac에는 proband2·4가 있고, 서버에는 그 대신 proband6·12가 있습니다.

```bash
python stage2_axes_rep.py              # 20회, Mac 약 10분, 서버 약 10분
```

값은 서버 / Mac 순서입니다. 괄호 안은 base보다 좋았던 반복의 비율입니다.

| 변형 | RealWorld만 학습: cross | base 대비 | 전체 학습: cross | base 대비 | 전체 학습: 같은 기기 안 bacc |
|---|---|---|---|---|---|
| base | 0.677 / 0.711 | — | 0.825 / **0.839** | — | 0.734 / 0.748 |
| canon | 0.725 / 0.719 | +0.047 (95%) / +0.007 (60%) | 0.832 / 0.824 | +0.007 / −0.016 | 0.775 / 0.756 |
| canon_roll | 0.716 / 0.735 | +0.039 (65%) / +0.024 (65%) | 0.797 / 0.802 | −0.027 / −0.037 | 0.711 / 0.707 |
| arm | 0.680 / 0.708 | +0.003 / −0.004 | 0.776 / 0.795 | −0.048 / −0.044 | 0.711 / 0.753 |
| arm_stump | 0.640 / 0.620 | −0.037 / −0.091 | 0.669 / 0.683 | −0.155 / −0.157 | 0.659 / 0.682 |
| canon2* | 0.754 / **0.753** | **+0.076 (100%) / +0.042 (80%)** | **0.843** / 0.831 | +0.018 / −0.008 | 0.796 / 0.764 |
| canon2_xroll* | 0.756 / 0.733 | +0.079 (100%) / +0.022 (55%) | 0.821 / 0.812 | −0.003 / −0.027 | 0.772 / 0.735 |
| arm_signed* | **0.768** / 0.737 | +0.091 (100%) / +0.025 (60%) | 0.823 / 0.817 | −0.002 / −0.023 | **0.806 / 0.782** |

반복마다 cross의 표준편차는 RealWorld만 학습하면 0.04–0.07, 전체 학습하면 0.02–0.04입니다. 변형별 recall과 표준편차는 `stage2_axes_rep.log`에 있습니다.

- **subject 구성에 따라 효과 크기가 크게 달라집니다.** base의 BID W → lying은 서버에서 0.507, Mac에서 0.672입니다. 그래서 BID 부호 맞춤(canon)의 효과도 서버 +0.20, Mac +0.03입니다. 다만 두 곳 모두 표준편차가 줄었습니다(0.119 → 0.063, 0.099 → 0.027). 결과가 subject 몇 명에 좌우되므로 효과 크기는 믿지 말고 방향만 봅니다.
- **두 곳에서 방향이 같은 것**
  - RealWorld만 학습할 때 **canon과 canon2는 base보다 나쁘지 않습니다**. canon2는 base보다 좋았던 반복이 서버 100%, Mac 80%로 가장 꾸준합니다.
  - 부호를 버리면(canon_roll, arm) WESAD → upright가 오르는 대신 BID가 내려갑니다. arm, arm_stump는 어디서도 base보다 낫지 않습니다.
  - **전체 학습에서 같은 기기 안 bacc는 WESAD 방향까지 맞춘 변형이 높습니다**(canon2 +0.06 / +0.02, arm_signed +0.07 / +0.03). 기기마다 축이 다르면 모델이 기기를 자세 대신 쓸 수 있는데, 축을 맞추면 이 shortcut이 줄어 RealWorld 안의 자세 구분에 더 기대는 것으로 보입니다.
- **두 곳에서 다른 것**: 전체 학습 cross는 서버에서는 canon2가 1위(20회 중 10회)였고, Mac에서는 base가 1위(13회)였습니다. 차이가 ±0.02 안이라, 세 기기를 모두 학습하면 축 맞추기로 cross가 크게 바뀌지 않는다고 보는 것이 맞습니다.
- **정리**
  - BID 부호 반전(`axes.canonical`)은 문서 근거가 있고, 두 곳 모두에서 손해가 없거나 작고 결과를 안정시킵니다. still branch의 기본 전처리로 둡니다.
  - WESAD 방향 맞춤(canon2, arm_signed)은 기기 간 전이와 같은 기기 안 bacc 모두에서 가장 꾸준히 좋습니다. 하지만 방향을 자세 가정(*)으로 정했으므로, 쓰려면 E4 착용 방향을 자세와 상관없는 근거로 정해야 합니다. 예를 들어 걷기 중 x 평균의 부호를 보거나 WESAD 프로토콜 문서를 확인하는 방법이 있습니다.
  - 그래도 RealWorld만 학습한 cross는 0.68–0.77이라, 손목만으로 lying/upright를 기기 간에 나누는 것은 여전히 약합니다. lying/upright를 router에서 합치는 쪽도 함께 검토합니다.

**WESAD 착용 방향을 걷기 구간으로 판정** (`axes.wesad_walk_orientation`, `axes.WESAD_X_ELBOW`)

자세 가정을 없애려고, WESAD 원본 E4 기록 전체(`S*_E4_Data.zip`의 ACC.csv)에서 label 없이 걷기 같은 10초 window를 찾았습니다. 기준은 움직임 크기의 주된 주파수가 1.4–2.6 Hz이고, 그 대역 power 비율이 0.5를 넘고, 표준편차가 0.08–0.6 g인 것입니다. 걸을 때 팔이 늘어지면 손 쪽 축이 음수입니다(RealWorld 걷기 x 평균 −0.90).

| 판정 | subject | 걷기 window | 걷기 x 중앙값 |
|---|---|---|---|
| +x = 팔꿈치 쪽 (10명) | S2, S5, S6, S7, S8, S9, S10, S13, S15, S16 | 4–15개 | +0.54 – +0.90 |
| +x = 손 쪽 (5명) | S3, S4, S11, S14, S17 | 6–12개 | −0.76 – −0.86 |

- subject 안에서 걷기 window의 부호가 15명 모두 100% 일치했습니다.
- 정지 구간의 x 부호와도 15명 모두 같아서, 앞의 자세 가정("앉으면 손이 팔꿈치보다 낮다")이 맞았다는 것도 확인했습니다.
- 주로 쓰는 손과는 관계가 없었습니다(왼손잡이 S8도 팔꿈치 쪽). 기기를 차는 방향이 사람마다 달랐던 것으로 보입니다.
- label을 쓰지 않는 보정이라 test와 EESM19 subject에도 같은 방법을 쓸 수 있습니다.

새 변형 canon3와 arm_signed3는 canon2, arm_signed와 같지만 WESAD를 subject별로 뒤집습니다. canon2는 WESAD 전체를 다수 기준으로 뒤집어서 5명이 반대로 남았습니다. 변형이 늘어 난수 순서가 바뀌었으므로 아래 표는 새 반복(Mac, 20회) 안에서만 비교합니다.

| 변형 | RealWorld만 학습: cross | base 대비 (좋았던 비율) | WESAD → upright | 전체 학습: cross | base 대비 (좋았던 비율) | 전체 학습: WESAD → upright | 전체 학습: 같은 기기 안 bacc |
|---|---|---|---|---|---|---|---|
| base | 0.692 | — | 0.537 | 0.827 | — | 0.897 | 0.719 |
| canon | 0.711 | +0.019 (80%) | 0.533 | 0.822 | −0.005 (20%) | 0.836 | 0.743 |
| canon2 (다수 기준) | 0.748 | +0.056 (95%) | 0.655 | 0.828 | +0.001 (40%) | 0.853 | 0.750 |
| arm_signed (다수 기준) | 0.716 | +0.024 (50%) | 0.789 | 0.816 | −0.011 (30%) | 0.843 | 0.773 |
| **canon3 (걷기 기준)** | **0.759** | **+0.067 (100%)** | 0.697 | 0.854 | +0.026 (80%) | 0.917 | 0.763 |
| **arm_signed3 (걷기 기준)** | 0.750 | +0.058 (90%) | **0.885** | **0.856** | **+0.029 (85%)** | **0.932** | **0.782** |

- **subject별로 맞추자 처음으로 전체 학습에서도 base를 이겼습니다.** canon3와 arm_signed3가 20회 중 18회 1위였습니다. 이전 변형은 모두 전체 학습에서 base와 같거나 낮았습니다.
- 차이는 WESAD에서 나옵니다. 전체 학습에서 canon3 − canon2는 WESAD → upright +0.064이고 20회 모두 더 좋았습니다. 반대로 남아 있던 5명이 맞춰진 효과입니다.
- RealWorld만 학습할 때는 canon3가 20회 모두 base보다 좋았습니다(+0.067). arm_signed3는 WESAD → upright 0.885로 가장 높고 BID W → lying은 0.59로 낮습니다. 부호 있는 전완 기울기 하나에 기대는 trade-off는 남아 있습니다.
- 반복 사이 표준편차는 0.02–0.05입니다.

**서버 반복 (팀 split의 subject pool, 전체 학습, 20회, `stage2_axes_rep3.log`)**

| 변형 | cross | base 대비 (좋았던 비율, 1위 횟수) | BID W → lying | WESAD → upright | 같은 기기 안 bacc |
|---|---|---|---|---|---|
| base | 0.832 ± 0.042 | — (2회) | 0.973 | 0.860 | 0.746 |
| canon | 0.832 ± 0.021 | 0.000 (40%) | 0.958 | 0.798 | 0.785 |
| canon2 (다수 기준) | 0.849 ± 0.028 | +0.017 (60%, 2회) | 0.968 | 0.816 | 0.805 |
| arm_signed (다수 기준) | 0.827 ± 0.030 | −0.005 (35%) | 0.898 | 0.788 | 0.810 |
| **canon3 (걷기 기준)** | **0.873** ± 0.027 | **+0.042 (85%, 7회)** | **0.967** | **0.916** | 0.805 |
| **arm_signed3 (걷기 기준)** | **0.875** ± 0.027 | **+0.043 (85%, 9회)** | 0.929 | 0.915 | **0.827** |

- **서버와 Mac 모두 canon3와 arm_signed3가 전체 학습에서 base를 이겼습니다.** cross는 서버 +0.042/+0.043, Mac +0.026/+0.029이고, 1위는 서버 20회 중 16회, Mac 18회였습니다. WESAD → upright는 canon2보다 서버 +0.10, Mac +0.06 높습니다.
- 같은 기기 안 bacc도 두 곳 모두 base보다 높습니다(서버 0.746 → 0.805/0.827, Mac 0.719 → 0.763/0.782). 기기마다 축이 다를 때 생기던 기기 shortcut이 줄어든 것으로 보입니다.
- 두 변형의 차이는 BID입니다. arm_signed3는 BID W → lying이 서버 0.929, Mac 0.926으로 base보다 0.04–0.05 낮습니다. canon3는 base와 거의 같습니다(0.967/0.971).
- **결정: still branch의 기본 전처리는 canon3**로 합니다. BID 부호 반전과 WESAD subject별 방향 맞춤을 적용하고 3축 feature는 그대로 씁니다. cross는 arm_signed3와 같으면서 BID를 잃지 않고, 근거가 문서와 label 없는 걷기 구간이라 순환 논리가 없습니다.

**서버 반복 (같은 log, RealWorld만 학습 → 시계로 전이, 20회)**

| 변형 | cross | base 대비 (좋았던 비율, 1위 횟수) | BID W → lying | WESAD → upright | 같은 기기 안 bacc |
|---|---|---|---|---|---|
| base | 0.675 ± 0.076 | — (1회) | 0.525 | 0.478 | 0.848 |
| canon | 0.724 ± 0.067 | +0.049 (95%) | 0.726 | 0.470 | 0.849 |
| canon2 (다수 기준) | 0.769 ± 0.052 | +0.094 (95%) | 0.719 | 0.660 | 0.848 |
| arm_signed (다수 기준) | 0.794 ± 0.046 | +0.119 (95%, 3회) | 0.616 | 0.803 | 0.879 |
| **canon3 (걷기 기준)** | 0.787 ± 0.049 | +0.112 (95%, 4회) | **0.728** | 0.718 | 0.851 |
| **arm_signed3 (걷기 기준)** | **0.817** ± 0.041 | **+0.142 (95%, 11회)** | 0.618 | **0.889** | **0.881** |

- RealWorld만 학습할 때 축 맞추기 효과는 서버가 Mac보다 큽니다. canon3는 base 대비 서버 +0.112, Mac +0.067입니다.
- 서버에서는 arm_signed3가 canon3보다 cross가 0.03 높습니다. Mac은 canon3가 0.009 높았습니다. 차이는 전부 WESAD → upright(0.889 vs 0.718)에서 나옵니다. 대신 BID W → lying은 0.618로 canon3(0.728)보다 0.11 낮습니다. Mac과 같은 trade-off입니다.
- 결정(canon3)은 바꾸지 않습니다. 실제로 쓰는 전체 학습에서는 둘의 cross가 같고, canon3만 BID를 잃지 않습니다.

## 7. 연결 검증, 구조 비교, 최종 평가 (2026-12-06)

출처는 Notion 「2026-12-06 결과」 페이지와 서버 노트북입니다. 노트북 7개는 출력을 지우고 [`router_followup/`](router_followup/)에 넣었고, 요약 CSV는 `router_followup/results/`에 있습니다. 노트북은 commit `f264dcb`의 `code/exp9` 모듈(`router.py`, `stage2*.py`)을 import해서 돌았습니다. 가중치와 예측 npz는 Drive 백업 `wearable_backup/10_router_followup/`에만 두고, hash는 7-8절에 적었습니다. 검산이 가능한 숫자는 모두 맞았습니다(Cross, BA, 오류 건수 등).

| 노트북 | 내용 | 절 |
|---|---|---|
| `01_existing_router_review` | 기존 결과·환경 점검 | — |
| `02_still_head_improvement` | base / canon3 / arm_signed3 still head를 R3에 연결 | 7-1 |
| `03_router_structure_analysis` | 5/4/3-class, flat vs hierarchical, oracle | 7-2, 7-3 |
| `04_router_hr_improvement` | BID HR 추가 | 7-4 |
| `05_router_final_evaluation` | 최종 R3 재학습, test·EESM19 1회 평가 | 7-5 |
| `06_backup_and_documentation` | 백업 목록 점검 | — |
| `07_eesm19_orientation_check` | EESM19 걷기 기준 방향 판정 | 7-6 |

### 7-1. canon3 still head를 1단 R3에 연결 (val, split 1개)

| 지표 | base | canon3 | 차이 |
|---|---|---|---|
| RealWorld still bacc | 0.772 | 0.867 | +0.095 |
| RealWorld lying recall | 0.835 | 0.996 | +0.162 |
| RealWorld upright recall | 0.709 | 0.737 | +0.028 |
| BID W → lying | 0.980 | 0.961 | −0.019 |
| WESAD → upright | 0.880 | 0.892 | +0.012 |
| cross | 0.851 | 0.897 | +0.046 |

- 1단 R3와 연결해도 canon3가 base보다 좋습니다. 6-2의 반복 실험과 방향이 같습니다.
- 개선은 대부분 lying에서 나옵니다. upright recall은 0.74에 머뭅니다.
- split 1개 결과입니다. 6-2에서 효과 크기가 subject 구성에 따라 크게 흔들렸으므로 방향만 봅니다.

### 7-2. class를 어디까지 합칠지 (5 / 4 / 3-class)

| 지표 | 5-class | 4-class (lying + upright → still) | 3-class (+ locomotion + vigorous → moving) |
|---|---|---|---|
| accuracy | 0.894 | 0.932 | 0.933 |
| balanced accuracy | 0.886 | **0.959** | 0.948 |
| macro F1 | 0.871 | **0.952** | 0.944 |
| Cohen κ | 0.827 | 0.878 | 0.877 |

- 5-class 오류 19,443건 중 7,028건(36.2%)이 lying ↔ upright 혼동입니다. 둘을 합치면 오류가 12,415건으로 줄어듭니다.
- 결론: 핵심 router는 sleep / still / moving 3-class로 두고, 자세가 필요할 때만 2단 head를 씁니다.
- 주의: 점수만 보면 lying과 upright만 합친 4-class가 3-class보다 높습니다. moving head는 이미 0.99 이상이라 locomotion과 vigorous를 합칠 이유는 이 표에 없습니다. 3-class를 고른 근거는 "1단 R3가 이미 3-class"라는 구조적 이유입니다.

### 7-3. flat 3-class vs hierarchical (val)

| 모델 | 구조 | macro F1 | still recall | 전환/h |
|---|---|---|---|---|
| flat window | 10 s feature, LightGBM | 0.855 | 0.654 | 40.4 |
| flat context | + 과거 5분 feature, LightGBM | 0.922 | 0.831 | 13.1 |
| hierarchical binary | 같은 context feature, sleep/wake → still/moving 2단 LightGBM | 0.921 | 0.806 | 11.7 |
| **R3** | \|acc\| 1채널 CNN + causal GRU | **0.944** | **0.914** | **4.0** |
| hierarchical oracle | sleep/wake 정답을 준 가상 평가 | 0.984 | 0.992 | 5.1 |

- **같은 feature에서 flat과 hierarchical의 차이는 0.001입니다.** 구조보다 과거 맥락이 중요합니다(flat window → flat context +0.068).
- R3가 실제 모델 중 가장 좋고 전환도 window 모델보다 약 90% 적습니다. 핵심 router로 R3를 유지합니다.
- oracle이 0.984이므로 남은 오류는 대부분 sleep / wake 판단에서 나옵니다. R3 예측으로 직접 나눠 보면 BID sleep/wake 오류가 93%입니다(7-8).
- 회의 결정("정규화 후 flat vs hierarchical")의 답입니다. hierarchical 구조 자체로 얻는 이득은 없고, 이득은 맥락에서 나옵니다.

### 7-4. BID에서 HR 추가 (val, BID만)

| 입력 | macro F1 | BA | wake recall |
|---|---|---|---|
| ACC | 0.574 | 0.646 | 0.530 |
| HR | 0.492 | 0.576 | 0.519 |
| ACC + HR | 0.572 | 0.642 | 0.521 |
| ACC + context | 0.630 | 0.729 | 0.675 |
| ACC + HR + context | 0.641 | 0.738 | 0.680 |

- HR을 단순히 더하면 오르지 않습니다. 맥락을 넣었을 때 크게 오르고(+0.056), 그 위에 HR은 +0.012입니다.
- 결론: ACC 기반 R3를 유지하고 HR은 나중에 보조 정보로 씁니다.

### 7-5. 최종 R3 test와 EESM19 external

R3를 train(563,954 window)으로 다시 학습하고, val(187,375 window) macro F1이 가장 높은 epoch(8 epoch 중)을 골라 `final_R3_router.pt`로 저장했습니다. test와 EESM19는 이 가중치를 고정한 채 한 번만 평가했습니다.

| 평가 | 결과 |
|---|---|
| test macro F1 / BA / accuracy / κ | 0.952 [0.934, 0.965] / 0.947 / 0.953 / 0.912 |
| test recall (sleep / still / moving) | 0.972 / 0.924 / 0.944 |
| test BID wake recall | 0.539 [0.451, 0.629] |
| test WESAD moving recall | 0.222 (**9 window, 합성 경계 artifact**. 7-8) |
| EESM19 포함 합성 하루 macro F1 | 0.960 |
| EESM19 구간 accuracy | 0.949 |
| EESM19 sleep / wake macro F1 | 0.909 [0.894, 0.922] (sleep recall 0.968, wake recall 0.858 [0.815, 0.898]) |

- val에서 고른 R3가 처음 보는 subject와 처음 보는 데이터셋에서도 유지됩니다.
- 대괄호는 subject 단위 bootstrap 95% CI입니다(7-8).
- 약한 곳은 BID wake(0.54)입니다. WESAD moving 0.22는 모델의 약점이 아니라 합성 하루 경계에서 생긴 숫자입니다(7-8).

### 7-6. EESM19 걷기 기준 방향 판정 (탐색)

6-2의 WESAD 방법(10 s window, 보행 주파수 1.4–2.6 Hz, 대역 비율 > 0.5)을 EESM19(GENEActiv)에 적용했습니다. 판정 조건은 걷기 후보 6개 이상, recording 2개 이상, **Y축** \|중앙값\| ≥ 0.5, 부호 일치율 ≥ 90%, recording 간 같은 부호입니다.

- 20명 모두 걷기 후보가 있었지만 조건을 만족한 사람은 0명이었습니다(Y축 성분 부족 17명, 부호 불일치 3명).
- 결론: 방향 보정은 보류합니다. R3는 회전과 부호에 무관한 \|acc\|를 쓰므로 영향이 없습니다.

**X축 재판정 (2026-12-09, `eesm19_axis_recheck.py`)**

12-06에는 걷기 중 음수가 큰 축이 X인 사람이 몇 명 보여서(sub-001 −0.64, sub-018 −0.90 등) GENEActiv의 전완 축이 X일 수 있다고 적었습니다. 문서와 데이터로 다시 확인했고, **X축 가설은 맞지 않았습니다.**

- **문서**: GENEActiv Instructions for Use(1.2 rev 7, p.19)의 그림에서 +Y가 crown 쪽, 즉 전완 방향입니다. X는 12시 방향(전완을 가로지름), Z는 화면에 수직입니다. 팔을 늘어뜨리면 +Y가 왼손은 아래, 오른손은 위를 향합니다. 원래 판정의 Y축 선택이 맞았습니다. `unify.py`는 축을 바꾸지 않습니다.
- **같은 규칙을 X / Y / Z에 모두 적용**: 전체 후보로는 세 축 모두 20명 중 0명 통과입니다. 1분 이상 이어진 후보만 쓰면 X 2명(sub-001 −, sub-016 +, 부호 반대), Z 1명(sub-001)입니다. sub-001은 X와 Z가 둘 다 통과해서 팔을 늘어뜨린 자세가 아닙니다.
- 앞에서 X가 음수로 큰 5명은 20명 중 일부만 고른 것이었습니다. 나머지는 X가 0 근처이거나 양수입니다.

| 걷기 후보 | window | 중력 성분 \|중앙값\| X / Y / Z | 가장 큰 축 X / Y / Z |
|---|---|---|---|
| 전체 | 4,323 | 0.52 / 0.38 / 0.56 | 31% / 26% / 43% |
| 1분 이상 bout | 2,304 | 0.55 / 0.28 / 0.67 | 29% / 20% / 51% |

- **원인은 축이 아니라 걷기 후보입니다.** 팔을 늘어뜨리고 걸으면 전완 축(Y)이 중력과 거의 나란해야 합니다(RealWorld 걷기 x −0.90, WESAD 15명 모두 부호 100% 일치). EESM19 후보에서는 1분 이상 이어진 구간에서도 Y가 가장 작고 Z(화면 수직)가 가장 큽니다. 손이 몸 앞에 있는 동작(물건 들기, 손을 쓰는 일)이나 걷기가 아닌 리듬 있는 움직임이 \|acc\| 주파수 조건만으로 걸린 것으로 보입니다. EESM19 recording은 10.8–24 h로 낮 시간도 들어 있습니다.
- **결론: EESM19 방향 보정은 하지 않습니다.** label 없는 걷기 기준으로는 subject별 방향을 정할 근거가 없습니다. still head를 EESM19에 쓰려면 방향에 무관한 feature(전완 기울기 \|g_y\| 대신 roll 무작위 학습 등)를 쓰거나, still head 결과를 EESM19에서는 exploratory로만 보고합니다. R3(\|acc\|)에는 영향이 없습니다.

### 7-7. 현재 최종 구성

| 항목 | 선택 |
|---|---|
| 핵심 router | sleep / still / moving, R3 (\|acc\| 1채널, window 평균 제거, 1D CNN + causal GRU) |
| 미래 정보 | 쓰지 않음 (window가 끝난 뒤의 데이터 미사용) |
| still head | canon3 + LightGBM, lying / upright (선택적) |
| moving head | R1, locomotion / vigorous (선택적) |
| HR | 나중에 보조 정보로 |
| EESM19 방향 보정 | 하지 않음 (7-6. 문서상 전완 축은 Y, 걷기 후보가 걷기로 보기 어려움) |
| 주요 지표 | macro F1, BA, class별 recall |

### 7-8. v1 검산 (2026-12-09, `check_v1.py`)

12-06의 최종 R3를 **v1**로 고정합니다. 새로 학습하지 않고 저장된 예측만 다시 읽었습니다. 이 검산은 Codex(gpt-6.2-astra) 검토에서 나온 질문에 답한 것입니다.

```bash
FOLLOWUP_ROOT=<Drive의 10_router_followup> DERIVED_ROOT=<Drive의 derived/exp9_teamsplit> python check_v1.py
```

(`DERIVED_ROOT`에서는 `synth/days_*.json`만 씁니다. 기본값은 저장소 아래 `_derived/`.)

**WESAD moving 0.222**
- test에서 WESAD moving window는 **9개**(8일)뿐이고, 9개 모두 ±1 window 안에 다른 dataset이나 다른 날의 경계가 있습니다.
- S1에서 WESAD label은 모두 still이라, WESAD에는 원래 moving이 없습니다. window의 dataset은 가운데 sample로, label은 window 안의 최빈값으로 정해서(`windows.py`), 합성 경계에서 둘이 어긋난 window입니다.
- 결론: 모델의 약점이 아닙니다. 보고할 때는 빼거나 각주로 처리합니다. 합성 경계 window를 평가에서 빼는 규칙은 v2에서 정합니다.

**oracle과의 차이 분해** (val, 기존 R3 예측 `08_router3_predictions.npz`)

| 고친 오류 | macro F1 |
|---|---|
| 없음 (R3) | 0.944 |
| BID W → sleep만 (5,259개) | 0.966 |
| still ↔ moving만 (499개) | 0.952 |
| BID sleep ↔ wake 전부 (11,508개) | **0.991** |
| sleep ↔ wake 전부 (11,905개) | 0.992 |

- R3 오류 12,404개 중 **92.8%가 BID sleep ↔ wake**입니다. 방향은 양쪽입니다. W → sleep이 5,259개, sleep → wake가 6,249개로 오히려 더 많습니다.
- 그래서 병목은 "밤중 W를 못 잡는 것"만이 아니라 "BID 수면 중 움직임을 깨어 있음으로 보는 것"도 같은 크기입니다. sleep → wake 오류는 sleep window가 sleep expert에 가지 않는다는 뜻이라 downstream 손실이 더 클 수 있습니다.
- hierarchical oracle(0.984)은 R3가 아니라 LightGBM 2단 모델입니다. 위 표는 R3 예측 자체를 고친 값이라 더 직접적인 분해입니다.

**subject 단위 bootstrap 95% CI** (dataset마다 subject를 따로 복원추출, 1,000회)

| 평가 | 지표 | 값 [95% CI] |
|---|---|---|
| test (RealWorld 3, WESAD 3, BID 9명) | macro F1 | 0.951 [0.934, 0.965] |
| | BID wake recall | 0.539 [0.451, 0.629] |
| | BID sleep / wake macro F1 | 0.777 [0.742, 0.815] |
| | RealWorld moving recall | 0.945 [0.847, 0.998] |
| EESM19 합성 하루 (EESM19 20명) | macro F1 | 0.960 [0.944, 0.970] |
| | EESM19 sleep / wake macro F1 | 0.909 [0.894, 0.922] |
| | EESM19 wake recall | 0.858 [0.815, 0.898] |

- test의 RealWorld·WESAD는 3명씩이라 그쪽 지표의 CI가 넓습니다.
- BID wake recall은 CI 상한도 0.63이라, 0.54가 우연히 낮게 나온 값은 아닙니다.

**평가 원칙 (v2부터)**
- 위 test 숫자를 v1 최종으로 고정합니다. test에서 본 약점(BID sleep/wake)을 고친 v2는 val로만 고르고, 같은 test로 다시 잰 점수에는 "test 약점 확인 후 재평가"라고 표시합니다.
- EESM19를 보고 정한 축 규칙의 결과는 exploratory로 따로 적습니다.

**v1 파일** (Drive `wearable_backup/10_router_followup/`, 저장소에는 없음. SHA-256 앞 16자리)

| 파일 | SHA-256 |
|---|---|
| `models/final_R3_router.pt` | `f0f70953d0aa549e` |
| `models/still_canon3.joblib` | `7034dd44aeb6fae6` |
| `models/still_base.joblib` | `73c3fde57b2acf60` |
| `models/still_arm_signed3.joblib` | `15f836d2ded78a96` |
| `models/flat_context.joblib` | `5ad9bd23d0b564e6` |
| `models/hierarchical_binary.joblib` | `c1de4ca9d20408d6` |
| `results/10_R3_test_predictions.npz` | `d0ee142c4c3ae1ca` |
| `results/10_R3_test_eesm19_predictions.npz` | `0e642246d3b1c22f` |
| `results/08_router3_predictions.npz` | `20d68ef3d2ae6049` |

- 학습 설정: seed 0, 8 epoch, batch 512, seq_len 60(10분), lr 2e-3, mode `magart`, 조건 S1. val macro F1이 가장 높은 epoch 5(0.9519)를 골랐습니다(`10_final_R3_training.log`).
- `final_router_config.json`에는 `stage1_checkpoint_available: false`, `independent_test_completed: false`로 남아 있습니다. 최종 평가 전에 쓴 파일이라 그렇고, 실제로는 checkpoint가 있고 test도 끝났습니다.
- 팀 split은 [`team_split/subject_splits.csv`](team_split/subject_splits.csv)에 넣었습니다(seed 42, 60/20/20, EESM19 external). 같은 seed여도 Mac의 자체 split과 subject 구성이 다르니, 서버 결과를 재현할 때는 이 파일을 씁니다.

### 7-9. v1 figure와 BID wake 오류의 위치 (2026-12-10, `v1_figures.py`)

팀 보고서에 넣을 figure 4개를 그렸습니다. 7-8과 같이 Astrago에 저장된 최종 R3 test 예측(`10_R3_test_predictions.npz`)과 서버 `synth/days_test.json`만 다시 읽고, 새로 학습하지 않았습니다. 그림 안 글자는 보고서에 맞춰 영어입니다.

```bash
FOLLOWUP_ROOT=<Drive의 10_router_followup> DERIVED_ROOT=<Drive의 derived/exp9_teamsplit> python v1_figures.py   # 결과: v1_figures/
```

- 합성 하루 안에서 window j는 j × 320 sample에서 시작합니다. 밤의 시작은 그 밤의 첫 labeled window입니다.
- BID subject는 원래 ID 대신 wake recall이 높은 순서로 **Subject 1–9**라고 씁니다(figure A와 C가 같은 번호). 원래 ID와의 대응은 script를 실행하면 콘솔에만 나옵니다.
- 검산: BID W window는 subject별, 시간대별, 종류별 합계가 모두 9,737개입니다. 오류 분해의 합계는 전체 오류 8,451개와 같습니다.

| figure | 내용 | 주요 숫자 |
|---|---|---|
| [A](v1_figures/fig1_timeline.png) | 합성 하루 1개의 정답, R3 예측, P(sleep) | test_034 (Subject 8): BID wake recall 0.52, 예측 전환 3.3회/h |
| [B](v1_figures/fig2_error_breakdown.png) | 최종 test 오류 분해 | BID W → sleep 4,492개(53.2%), sleep → still 2,797개(33.1%), RealWorld moving → still 680개(8.0%) |
| [C](v1_figures/fig3_bid_subjects.png) | BID test subject 9명의 wake / sleep recall | wake 0.35–0.79, sleep은 9명 모두 0.94 이상 |
| [D](v1_figures/fig4_bid_wake_timing.png) | 밤 시작 후 시간, W 종류별 wake recall | 아래 표 |

**최종 R3의 오류 분해** (7-8 표는 기존 R3 val 예측입니다)

| R3 예측 | 오류 | BID W → sleep | BID sleep → wake | 둘의 몫 |
|---|---|---|---|---|
| 기존 R3, val | 12,404 | 5,259 | 6,249 | 92.8% |
| 최종 R3, val | 10,623 | 6,163 | 3,647 | 92.3% |
| 최종 R3, test | 8,451 | 4,492 | 2,800 | 86.3% |

**BID wake recall 0.539는 두 종류의 W를 섞은 값입니다** (test, subject bootstrap 95% CI 1,000회)

| W 종류 | window | wake recall [95% CI] |
|---|---|---|
| 잠들기 전 (첫 sleep epoch 전) | 5,191 | **0.888** [0.795, 0.974] |
| 수면 중 깬 구간 (WASO) | 4,227 | **0.149** [0.083, 0.217] |
| 마지막 기상 후 | 319 | 0.019 [0.000, 0.043] |

- 밤 시작 후 첫 1시간의 recall은 0.84이고, 1시간이 지나면 0.14 이하입니다. **R3는 수면 중에 깨는 것을 거의 잡지 못합니다.** v2에서 고칠 대상은 WASO입니다.
- **잠들기 전 0.89는 합성 경계 덕을 봅니다.** 낮 → 밤 경계 뒤 15분 안의 W는 recall이 1.00입니다(0–5분 1,259개, 5–15분 1,919개). 낮의 still 상태가 GRU에 남아 이어지는 것으로 보입니다. 15분 이후는 0.72(15–30분), 0.69(30분 이후)입니다. 실제 연속 기록에서는 더 낮을 수 있습니다.
- **sleep → wake 오류는 잠든 직후에 몰려 있습니다.** 2,800개 중 59%가 첫 sleep epoch 뒤 10분 안, 25%가 10–30분입니다. 7-8에서 기존 R3를 보고 쓴 "수면 중 움직임을 깨어 있음으로 본다"보다는 **잠드는 시점을 늦게 따라가는 onset lag**가 주된 원인입니다.
- wake recall의 subject 간 차이(0.35–0.79)가 크지만, sleep recall은 모두 0.94 이상입니다. 평균 0.539는 몇 명이 끌어내린 값이 아닙니다.

## 8. Expert·cost 평가 (2026-12-09, `expert_eval.py`)

v1 router가 고른 branch의 expert만 실행했을 때 downstream 성능과 비용을 always-on, oracle routing과 비교했습니다. router는 다시 학습하지 않고 v1 예측을 그대로 씁니다. **밤중 W는 still이 맡습니다.** 밤에 router가 sleep이 아니라고 하면 W로 봅니다.

**출처**: router 예측만 Astrago(12-06 v1, Drive `10_router_followup/results/`)의 것입니다. window 재생성, EESM19 label 파일 추가와 unify, expert 학습·평가는 모두 Mac에서 했습니다(2026-12-09). 이후 작업은 Astrago에서 만든 데이터만 쓰기로 해서, 이 절은 Mac 결과로 남겨 둡니다.

```bash
DERIVED_ROOT=<derived/exp9_teamsplit> python expert_eval.py                  # val, test, test_eesm19
DERIVED_ROOT=<derived/exp9_teamsplit> python expert_eval.py --splits val     # val만
```

**준비**
- 팀 split window를 Mac에서 다시 만들었습니다(`synth/days_*.json` + `unified/`, 약 2.4 GB). label 순서가 서버의 v1 예측과 val 187,375 / test 180,199 / EESM19 310,932개 모두 같습니다.
- EESM19는 Mac에 2명분만 있어서 나머지 18명의 actigraphy·scoring·diary를 받았습니다(`download_data.sh` label 모드, 3.4 GB, `_derived/raw_extra/`). `data/`는 건드리지 않았습니다.
- window마다 원본 recording의 위치를 찾아 BID HR, WESAD EDA·TEMP·BVP를 붙였습니다(과거 구간만 씀).

**expert** (모두 LightGBM, 팀 still head와 같은 설정: 300 trees, lr 0.05, balanced. train split만으로 학습, 하이퍼파라미터 선택 없음)

| expert | 언제 실행 | 입력 | 출력 |
|---|---|---|---|
| sleep | route = sleep | \|acc\| feature + 과거 5·15분 맥락. `+HR`은 BID HR 추가 | NREM / REM |
| posture | route = still | 12-06 `still_canon3.joblib` 그대로 | lying / upright |
| activity | route = moving | RealWorld 3축 feature | walking / running / climbingup / climbingdown / jumping |
| stress | route = still | \|acc\| + WESAD EDA·TEMP·BVP (PPG·EDA는 이때만 켬) | stress / non-stress |
| sleep3 (비교용) | 밤 내내 | sleep과 같음 | W / NREM / REM. sleep expert가 W까지 맡는 경우 |

**downstream 성능** (test, macro F1. 괄호는 subject bootstrap 95% CI 2,000회, 차이는 같은 resample에서 계산)

| 과제 | oracle routing | R3 routing | 차이 (oracle − R3) | R3 W recall |
|---|---|---|---|---|
| 밤 W / NREM / REM, BID 9명 | 0.692 [0.638, 0.732] | 0.539 [0.468, 0.599] | **0.153 [0.127, 0.178]** | 0.539 |
| 같은 과제, sleep expert +HR | 0.729 [0.663, 0.781] | 0.575 [0.494, 0.635] | **0.154 [0.129, 0.178]** | 0.539 |
| 밤 W / NREM / REM, EESM19 20명 | 0.662 [0.652, 0.673] | 0.599 [0.586, 0.611] | 0.063 [0.055, 0.074] | 0.858 |
| RealWorld 7-class (자세 2 + 활동 5), 3명 | 0.761 [0.619, 0.837] | 0.743 [0.560, 0.832] | 0.018 [0.005, 0.058] | |
| WESAD stress vs non-stress, 3명 | 0.847 [0.714, 1.000] | 0.847 [0.714, 0.999] | 0.000 [0.000, 0.001] | |

- always-on은 모든 expert 출력이 있으므로 정확도를 oracle routing과 같게 봅니다(상한).
- val도 같은 모습입니다. BID 밤 차이 0.149 [0.135, 0.164], RealWorld 0.006, WESAD 0.000.
- **routing 손실은 거의 다 BID 밤에서 납니다.** BID에서 R3의 W recall이 0.54라 W의 절반이 sleep expert로 가서 NREM·REM이 됩니다. sleep → wake 오류로 sleep window가 W로 처리되는 것도 같이 들어 있습니다(7-8). HR은 sleep expert 안에서만 쓰여서 이 손실을 줄이지 못합니다.
- 활동과 스트레스는 손실이 거의 없습니다. WESAD는 99.6%가 still로 route되어 stress expert가 거의 항상 실행됩니다.

**sleep expert가 W까지 맡으면** (sleep3, 밤 내내 실행. 차이는 R3 routing − sleep3)

| 평가 | R3 routing | sleep3 | 차이 |
|---|---|---|---|
| BID | 0.539 | 0.464 | 0.075 [0.052, 0.092] |
| BID +HR | 0.575 | 0.515 | 0.060 [0.040, 0.076] |
| EESM19 | 0.599 | 0.308 | 0.291 [0.268, 0.315] |

- 세 경우 모두 sleep expert가 W를 맡는 쪽이 더 나쁩니다. EESM19에서는 sleep3의 W recall이 0.993이지만 kappa가 0.127입니다. BID에서 배운 W 판단이 다른 기기로 옮겨지지 않습니다.
- 그래서 **밤중 W는 still(router)이 맡는 지금 구성을 유지합니다.** 남은 손실은 router의 BID sleep / wake 판단을 고쳐야 줄어듭니다(다음 할 일 4).

**비용** (test 합성 하루 500 h, 전체 window 기준. 비율은 window 중 해당 expert·센서가 켜진 몫)

| 전략 | sleep expert, HR | posture | stress expert, PPG·EDA | activity | 밤중 PPG·EDA | router | expert tree 평가 / window |
|---|---|---|---|---|---|---|---|
| always-on | 100% | 100% | 100% | 100% | 100% | 없음 | 2,400 |
| oracle | 55.8% | 36.3% | 36.3% | 6.8% | 8.8% | 없음 | 488 |
| R3 | 57.2% | 36.1% | 36.1% | 6.7% | 7.3% | 0.58M MACs | 489 |

- R3 routing은 always-on보다 expert 연산이 약 4.9배 적고, PPG·EDA는 36%, HR은 57%만 켭니다. 호출률은 oracle과 거의 같습니다.
- 밤중 W를 still이 맡으므로 밤 window의 7.3%(EESM19 합성 하루에서는 16.5%)에서 stress expert와 PPG·EDA가 켜집니다. 밤에는 stress expert를 끄는 규칙을 둘지는 따로 정합니다.
- tree 평가 수는 LightGBM tree 개수 합(활동 expert는 5-class라 1,500)이고, router MAC과 같은 단위로 비교할 수 없습니다.

**주의**
- expert는 기본 LightGBM이라 절대값은 낮습니다(BID REM F1 0.44–0.50, EESM19 0.23). 이 절은 routing 방식 사이의 상대 비교만 봅니다.
- RealWorld, WESAD test는 3명씩이라 CI가 넓습니다.
- HR은 BID에만 있습니다. EESM19 밤은 IMU만 씁니다.
- test_eesm19 합성 하루의 낮 부분은 test와 같은 RealWorld·WESAD subject라 night만 평가했습니다.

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
