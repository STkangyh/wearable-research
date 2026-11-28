# Astrago 서버에서 데이터 받기

원본 데이터셋을 Mac에서 올리지 않고, 워크로드 안에서 원래 출처에서 직접 받습니다.
웹 UI 업로드는 파일당 2 GB가 한도라서 원본을 올리기 어렵기 때문입니다.

결과 폴더 구조는 저장소의 `data/`와 같습니다. 그래서 기존 스크립트에 `DATA_ROOT=/data/test/raw`(또는 `EESM19_ROOT=/data/test/raw/eesm19`)만 주면 그대로 동작합니다.

## 1. 인터넷 확인

```bash
curl -sI https://physionet.org | head -1; curl -sI https://github.com | head -1
```

## 2. 코드 받기 (데이터셋 경로 아래에 둬야 워크로드를 지워도 남음)

```bash
cd /data/test && git clone https://github.com/STkangyh/wearable-research.git
```

## 3-a. 테스트 워크스페이스: 최소 구성으로 동작만 확인

전체(약 54 GB, 풀면 약 90 GB)는 실제 연구용 워크스페이스에서 받습니다. 테스트에서는 아래 세 가지만 확인합니다.

```bash
tmux -u new -s dl                              # 끊겨도 계속 받도록 tmux 안에서. -u: 한글 깨짐 방지 (이미지 0.1은 LANG 미설정)
S=/data/test/wearable-research/code/server/download_data.sh
DRY_RUN=1 bash $S                              # 출처 4곳 접근, 크기 (받는 양 0)
bash $S wesad                                  # zip 받기·풀기·이어받기, 다운로드 속도 (2.2 GB)
EESM19_SUBJECTS="" bash $S eesm19              # OpenNeuro S3 경로 (최상위 파일 72 KB)
```

## 3. 받기 (tmux 안에서)

```bash
tmux -u new -s dl
bash /data/test/wearable-research/code/server/download_data.sh 2>&1 | tee -a /data/test/download.log
```

- `Ctrl+b` 다음 `d`로 빠져나와도 계속 받습니다. 다시 붙으려면 `tmux -u attach -t dl`.
- 받다가 끊기면 같은 명령을 다시 실행하세요. 끝난 데이터셋은 건너뛰고, 받다 만 파일은 이어서 받습니다.
- 먼저 목록과 크기만 보려면 `DRY_RUN=1 bash .../download_data.sh`

| 이름 | 출처 | 받는 크기 | 풀면 |
|---|---|---|---|
| `wesad` | uni-siegen sciebo | 2.2 GB zip | 약 17 GB |
| `realworld` | Uni Mannheim | 3.7 GB zip | 약 4 GB |
| `bid` | PhysioNet `bidsleep-dataset` 1.0.1 (SHA256 검증) | 6.4 GB zip | 약 28 GB |
| `eesm19` | OpenNeuro `ds005185` S3, 20명. 기본 `EESM19_FILES=label`: label 있는 밤(ses-001~004)의 actigraphy·scoring·diary만 | 3.6 GB (357 files) | 같음 |

EESM19 EEG까지 전부 받으려면 `EESM19_FILES=all`입니다 (1명당 6–24 GB, 20명 약 300 GB). 4번 주제(EEG teacher)를 할 때만 필요합니다.
`/data/wearable/raw`에 sub-019·020 전체를 받아 둔 상태에서 다시 실행하면, 이미 있는 파일은 건너뛰고 나머지 18명의 label 파일만 받습니다.

MIMIC-BP는 9번에 쓰지 않아서 넣지 않았습니다.

## 4. 서버에서 코드 돌릴 때

CPU가 256 core로 보이지만 워크로드에 할당된 것은 16 core입니다. thread를 제한하지 않으면 경합으로 크게 느려집니다.

```python
import torch; torch.set_num_threads(16)   # DataLoader num_workers는 8–12
```
