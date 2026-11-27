# Astrago 워크로드용 이미지: PyTorch + CUDA + code-server + 프로젝트 패키지
# 빌드 (Apple Silicon Mac에서도 반드시 amd64로):
#   docker buildx build --platform linux/amd64 -t <dockerhub-id>/wearable-gpu:0.1 --push .
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Seoul \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates git tmux htop unzip tzdata \
    && rm -rf /var/lib/apt/lists/*

# Astrago 가이드의 실행 명령이 code-server를 쓰므로 이미지에 포함
RUN curl -fsSL https://code-server.dev/install.sh | sh -s -- --method=standalone --prefix=/usr/local \
    && (code-server --install-extension ms-python.python || true) \
    && (code-server --install-extension ms-toolsai.jupyter || true)

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

COPY gpu_check.py /opt/tools/gpu_check.py

WORKDIR /workspace
EXPOSE 8080

# Astrago에서 Command 칸을 비워 두면 이 명령이 실행됨 (가이드와 같은 옵션)
CMD ["code-server", "--cert=false", "--auth=none", "--bind-addr=0.0.0.0:8080", "/workspace"]
