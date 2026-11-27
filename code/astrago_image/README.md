# Astrago 테스트용 이미지

`pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel` 위에 아래를 더한 이미지입니다.
- code-server: Astrago 가이드의 실행 명령이 code-server를 쓰는데, 기본 PyTorch 이미지에는 없음
- 프로젝트 패키지: pandas, scipy, scikit-learn, lightgbm, fvcore, mne 등
- GPU 점검 스크립트: `/opt/tools/gpu_check.py`

## 1. 빌드하고 Docker Hub에 올리기 (Mac)

Mac은 arm64이고 GPU 서버는 amd64라서, **반드시 `--platform linux/amd64`로 빌드**해야 합니다.
그냥 빌드하면 서버에서 `exec format error`로 바로 죽습니다.

```bash
cd astrago_image
docker login                       # Docker Hub 계정
docker buildx build --platform linux/amd64 \
  -t <dockerhub-id>/wearable-gpu:0.1 --push .
```

- OrbStack이 켜져 있으면 `docker` 명령을 그대로 쓸 수 있습니다.
- 베이스 이미지가 커서 처음 빌드할 때 약 10 GB를 내려받습니다. 디스크 여유 공간을 확인하세요.
- push할 때 베이스 레이어는 Docker Hub 안에서 재사용되므로, 실제 업로드는 추가한 레이어(1–2 GB)뿐입니다.
- Docker Hub 저장소를 **public**으로 두면 Astrago에서 "Private Image" 설정 없이 바로 쓸 수 있습니다.

## 2. Astrago 워크로드 설정 (가이드 순서대로)

| 항목 | 값 |
|---|---|
| 잡 종류 | 인터랙티브 잡 |
| GPU 선택 | 토글 켜고 MIG `3g.40gb` 1개 |
| CPU / MEM | 예: 16 Core / 125 GB (가이드 예시) |
| 이미지 | Custom → `<dockerhub-id>/wearable-gpu:0.1` |
| 데이터셋 경로 | 워크스페이스 데이터셋 (예: test_1) → Mount Path `/data/test` |
| 실행 명령 | `code-server --cert=false --auth=none --bind-addr=0.0.0.0:8080 /workspace` (비워 두면 이미지 기본 명령이 같은 내용으로 실행됨) |
| 포트 | 8080 → 서비스 포트 30000–32767 중 하나 |

## 3. 점검

워크로드 웹 터미널(또는 code-server 터미널)에서 실행합니다.

```bash
python /opt/tools/gpu_check.py --data /data/test
```

정상이면 이렇게 나옵니다.
- `torch.cuda.is_available() = True`
- MIG 인스턴스 1개, 메모리 약 40 GiB
- 1D CNN 학습이 GPU에서 CPU보다 수십 배 빠름
- `/data/test` 읽기/쓰기 OK

`[FAIL] CUDA를 쓸 수 없습니다`가 나오면 워크로드의 GPU 선택 토글을 확인하세요.

## 주의

- 데이터와 결과는 반드시 데이터셋 경로(`/data/test`)에 저장하세요. 컨테이너 안의 다른 위치는 워크로드를 지우면 사라집니다 (가이드 8쪽).
- `--auth=none`이라 포트를 아는 사람은 누구나 code-server에 접속할 수 있습니다. 외부에 노출되는 서비스 포트라면, 비밀번호 방식(`--auth=password` + 환경 변수 `PASSWORD`)으로 바꾸는 것을 권장합니다.
