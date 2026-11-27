"""Astrago 워크로드 점검 스크립트.

사용법 (워크로드 터미널에서):
    python /opt/tools/gpu_check.py                  # 전체 점검
    python /opt/tools/gpu_check.py --data /data/test  # 데이터셋 마운트 경로 지정
    python /opt/tools/gpu_check.py --quick          # 짧게

확인 항목: CUDA/GPU 인식(MIG 포함), GPU 메모리, 행렬곱 속도(fp32/tf32/bf16),
작은 1D CNN 학습 속도(GPU vs CPU), CPU 코어 수, 데이터셋 경로 읽기/쓰기.
"""
import argparse, os, shutil, subprocess, sys, time

import torch
import torch.nn as nn

ok, warn, fail = "[OK]  ", "[WARN]", "[FAIL]"
results = []


def report(status, msg):
    results.append(status)
    print(f"{status} {msg}", flush=True)


def section(title):
    print(f"\n=== {title} ===", flush=True)


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def bench_matmul(dev, dtype, n, iters):
    a = torch.randn(n, n, device=dev, dtype=dtype)
    b = torch.randn(n, n, device=dev, dtype=dtype)
    for _ in range(3):
        a @ b
    sync(dev)
    t = time.perf_counter()
    for _ in range(iters):
        a @ b
    sync(dev)
    dt = (time.perf_counter() - t) / iters
    return 2 * n ** 3 / dt / 1e12  # TFLOPS


class TinyCNN(nn.Module):
    """10 s window @ 32 Hz, 3축 IMU 입력을 가정한 작은 모델."""

    def __init__(self, k=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(3, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 5, padding=2, stride=2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 128, 5, padding=2, stride=2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, k))

    def forward(self, x):
        return self.net(x)


def bench_train(dev, steps, amp):
    torch.manual_seed(0)
    m = TinyCNN().to(dev)
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    x = torch.randn(512, 3, 320, device=dev)
    y = torch.randint(0, 6, (512,), device=dev)
    lossf = nn.CrossEntropyLoss()
    use_amp = amp and dev.type == "cuda"
    for i in range(steps + 5):
        if i == 5:
            sync(dev)
            t = time.perf_counter()
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            loss = lossf(m(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    sync(dev)
    return (time.perf_counter() - t) / steps * 1000, loss.item()  # ms/step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("DATA_DIR", "/data/test"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true", help="GPU 없이 스크립트 동작만 확인")
    a = ap.parse_args()
    steps = 20 if a.quick else 100

    section("환경")
    print(f"python {sys.version.split()[0]} | torch {torch.__version__} | CUDA build {torch.version.cuda} | cuDNN {torch.backends.cudnn.version()}")
    print(f"CPU cores visible: {os.cpu_count()} | sched affinity: {len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else 'n/a'}")
    if shutil.which("nvidia-smi"):
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
        print("nvidia-smi -L:\n  " + out.replace("\n", "\n  "))
        if "MIG" in out:
            report(ok, "MIG 인스턴스가 보입니다 (예: 3g.40gb는 A100의 일부 slice)")
    else:
        print("nvidia-smi 없음 (컨테이너에 GPU가 붙지 않았거나 드라이버가 주입되지 않음)")

    section("GPU 인식")
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        report(ok, f"torch.cuda.is_available() = True, device_count = {n}")
        for i in range(n):
            p = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            print(f"  cuda:{i} {p.name} | SM {p.major}.{p.minor} | {p.multi_processor_count} SMs | "
                  f"mem free {free / 2**30:.1f} / {total / 2**30:.1f} GiB")
        dev = torch.device("cuda:0")
        report(ok if torch.cuda.is_bf16_supported() else warn, f"bf16 지원: {torch.cuda.is_bf16_supported()}")
    else:
        if not a.allow_cpu:
            report(fail, "CUDA를 쓸 수 없습니다. 워크로드 생성 시 GPU(MIG) 선택 토글을 켰는지 확인하세요.")
            sys.exit(1)
        report(warn, "CUDA 없음: --allow-cpu 모드로 CPU에서만 점검합니다")
        dev = torch.device("cpu")

    section("행렬곱 속도 (TFLOPS)")
    n = 2048 if a.quick or dev.type == "cpu" else 8192
    iters = 5 if dev.type == "cpu" else 20
    torch.backends.cuda.matmul.allow_tf32 = False
    print(f"  fp32 : {bench_matmul(dev, torch.float32, n, iters):7.2f}")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        print(f"  tf32 : {bench_matmul(dev, torch.float32, n, iters):7.2f}")
        if torch.cuda.is_bf16_supported():
            print(f"  bf16 : {bench_matmul(dev, torch.bfloat16, n, iters):7.2f}")

    section("작은 1D CNN 학습 속도 (batch 512, 3x320 입력)")
    ms_dev, loss = bench_train(dev, steps, amp=True)
    print(f"  {dev.type}: {ms_dev:.1f} ms/step (loss {loss:.3f})")
    if dev.type == "cuda":
        ms_cpu, _ = bench_train(torch.device("cpu"), max(5, steps // 10), amp=False)
        print(f"  cpu : {ms_cpu:.1f} ms/step  ->  GPU가 {ms_cpu / ms_dev:.1f}배 빠름")
        report(ok, "GPU 학습 동작 확인")

    section("데이터셋 경로")
    if os.path.isdir(a.data):
        entries = sorted(os.listdir(a.data))[:10]
        print(f"  {a.data} 내용 (최대 10개): {entries}")
        try:
            probe = os.path.join(a.data, ".astrago_write_test")
            with open(probe, "wb") as f:
                f.write(os.urandom(64 * 2**20))
            t = time.perf_counter()
            with open(probe, "rb") as f:
                f.read()
            mbps = 64 / (time.perf_counter() - t)
            os.remove(probe)
            report(ok, f"읽기/쓰기 가능 (64 MB 읽기 약 {mbps:.0f} MB/s, 캐시 영향 있음)")
        except OSError as e:
            report(warn, f"쓰기 실패: {e} (읽기 전용 마운트일 수 있음)")
        du = shutil.disk_usage(a.data)
        print(f"  여유 공간: {du.free / 2**30:.0f} GiB / {du.total / 2**30:.0f} GiB")
    else:
        report(warn, f"{a.data} 경로가 없습니다. 워크로드의 데이터셋 경로와 Mount Path를 확인하세요.")

    section("요약")
    print(f"OK {results.count(ok)} | WARN {results.count(warn)} | FAIL {results.count(fail)}")
    sys.exit(1 if fail in results else 0)


if __name__ == "__main__":
    main()
