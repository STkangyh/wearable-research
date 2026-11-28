#!/usr/bin/env bash
# Astrago 워크로드 안에서 원본 데이터셋을 원래 출처에서 직접 받는 스크립트.
# 결과 구조는 저장소의 data/ 와 같아서, 기존 스크립트에 DATA_ROOT=$DEST 만 주면 됩니다.
#
# 사용법 (tmux 안에서 실행 권장: 웹 터미널이 끊겨도 계속 받음):
#   bash download_data.sh                      # 9번에 필요한 4종 전부
#   bash download_data.sh wesad realworld      # 일부만
#   DRY_RUN=1 bash download_data.sh            # 받을 목록과 크기만 출력
#   DEST=/data/test/raw KEEP_ZIP=1 bash download_data.sh
#
# 데이터셋 (zip 크기 → 압축 해제 후):
#   wesad      WESAD (uni-siegen sciebo)                 2.2 GB → 약 17 GB
#   realworld  RealWorld HAR 2016 (Uni Mannheim)         3.7 GB → 약 4 GB
#   bid        BID Sleep (PhysioNet bidsleep-dataset)    6.4 GB → 약 28 GB, SHA256 검증
#   eesm19     EESM19 20명 (OpenNeuro S3, zip 없음)
#              EESM19_FILES=label (기본): label 있는 밤(ses-001~004)의 actigraphy·scoring·diary만. 18명 추가분 약 3.2 GB
#              EESM19_FILES=all: 피험자 폴더 전체 (EEG 포함, 1명당 6–24 GB)
# MIMIC-BP는 9번에 쓰지 않아서 넣지 않았습니다.
#
# 같은 명령을 다시 실행하면 끝난 데이터셋은 건너뛰고, 받다 만 파일은 이어서 받습니다.
set -euo pipefail

DEST="${DEST:-/data/test/raw}"
KEEP_ZIP="${KEEP_ZIP:-0}"
DRY_RUN="${DRY_RUN:-0}"
DATASETS=("$@")
[ ${#DATASETS[@]} -eq 0 ] && DATASETS=(wesad realworld bid eesm19)

WESAD_URL="${WESAD_URL:-https://uni-siegen.sciebo.de/public.php/dav/files/HGdUkoNlW1Ub0Gx}"
REALWORLD_URL="${REALWORLD_URL:-http://wifo5-14.informatik.uni-mannheim.de/sensor/dataset/realworld2016/realworld2016_dataset.zip}"
BID_URL="${BID_URL:-https://physionet.org/content/bidsleep-dataset/get-zip/1.0.1/}"
BID_DIR="a-multi-night-instantaneous-heart-rate-and-accelerometry-dataset-with-eeg-sleep-stage-labels-1.0.1"
EESM19_S3="https://s3.amazonaws.com/openneuro.org"
EESM19_DS="ds005185"
EESM19_SUBJECTS="${EESM19_SUBJECTS-$(printf 'sub-%03d ' $(seq 1 20))}"   # 빈 문자열이면 최상위 파일만
EESM19_FILES="${EESM19_FILES:-label}"   # label | all

log() { echo "[$(date '+%H:%M:%S')] $*"; }

size_of() {  # 원격 파일 크기 (redirect 따라감)
  # 숫자로 바꾸지 않고 문자열 그대로 출력: Ubuntu 기본 awk(mawk)는 2^31이 넘는 수를 2.24944e+09로 출력함
  curl -sIL --max-time 30 "$1" | tr -d '\r' | awk 'tolower($1)=="content-length:"{n=$2} END{print (n=="" ? 0 : n)}'
}

fetch_zip() {  # name url target_dir
  local name="$1" url="$2" target="$3"
  local zip="$DEST/_zips/$name.zip" marker="$target/.download_done"
  if [ -f "$marker" ]; then log "$name: 이미 받음, 건너뜀 ($target)"; return; fi
  local bytes; bytes=$(size_of "$url")
  log "$name: $(awk -v b="$bytes" 'BEGIN{printf "%.2f GB", b/1e9}') zip → $target"
  [ "$DRY_RUN" = 1 ] && return
  mkdir -p "$DEST/_zips" "$target"
  local got=0; [ -f "$zip" ] && got=$(wc -c < "$zip" | tr -d ' ')
  if [ "$bytes" -gt 0 ] && [ "$got" -eq "$bytes" ]; then
    log "$name: zip은 이미 다 받음, 압축 해제로 넘어감"
  else
    [ "$got" -gt 0 ] && log "$name: 받다 만 zip 발견 ($(awk -v b="$got" 'BEGIN{printf "%.2f GB", b/1e9}')), 이어서 받음"
    curl -L --fail --retry 5 --retry-delay 10 -C - -o "$zip" "$url"
  fi
  got=$(wc -c < "$zip" | tr -d ' ')
  if [ "$bytes" -gt 0 ] && [ "$got" -ne "$bytes" ]; then
    log "$name: 크기 불일치 (받음 $got, 기대 $bytes). 다시 실행하면 이어서 받습니다."; exit 1
  fi
  log "$name: 압축 해제"
  unzip -q -o "$zip" -d "$target"
  [ "$KEEP_ZIP" = 1 ] || rm -f "$zip"
  touch "$marker"
  log "$name: 완료 ($(du -sh "$target" | cut -f1))"
}

fetch_eesm19() {
  local target="$DEST/eesm19" marker="$DEST/eesm19/.download_done"
  local want="$EESM19_FILES $EESM19_SUBJECTS"   # 같은 설정으로 다 받은 적이 있을 때만 건너뜀
  if [ -f "$marker" ] && [ "$(cat "$marker")" = "$want" ]; then log "eesm19: 이미 받음, 건너뜀 ($target)"; return; fi
  # S3 목록: 데이터셋 최상위 파일(README, participants.tsv, task-*.json 등) + 지정한 피험자 폴더 전체
  python3 - "$EESM19_S3" "$EESM19_DS" "$target" "$DRY_RUN" "$EESM19_FILES" $EESM19_SUBJECTS <<'PY'
import os, re, sys, subprocess, urllib.parse, urllib.request
base, ds, target, dry, mode, subjects = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1", sys.argv[5], sys.argv[6:]
# label 모드: sessions.tsv + PSG label 있는 ses-001~004의 actigraphy(beh/*acq-acti*)와 events tsv(scoring1·2, diary 등)
LABEL = re.compile(r"/sub-\d+_sessions\.tsv$|/ses-00[1-4]/beh/[^/]*acq-acti[^/]*$|/ses-00[1-4]/eeg/[^/]*_events\.(tsv|json)$")

def listing(prefix, delimiter=False):
    out, tok = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if delimiter: q["delimiter"] = "/"
        if tok: q["continuation-token"] = tok
        x = urllib.request.urlopen(f"{base}?{urllib.parse.urlencode(q)}", timeout=60).read().decode()
        out += [(k, int(s)) for k, s in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", x, re.S)]
        m = re.search(r"<NextContinuationToken>([^<]+)<", x)
        if not m: return out
        tok = m.group(1)

files = listing(f"{ds}/", delimiter=True)            # 최상위 파일만
for s in subjects:
    sub = listing(f"{ds}/{s}/")
    files += sub if mode == "all" else [(k, n) for k, n in sub if LABEL.search(k)]
total = sum(s for _, s in files)
print(f"eesm19 ({mode}): {len(subjects)}명, {len(files)} files, {total/1e9:.1f} GB → {target}", flush=True)
if dry: sys.exit(0)
done = 0
for i, (key, size) in enumerate(files, 1):
    path = os.path.join(target, key[len(ds) + 1:])
    if os.path.exists(path) and os.path.getsize(path) == size:
        done += size; continue
    os.makedirs(os.path.dirname(path), exist_ok=True)
    subprocess.run(["curl", "-sS", "--fail", "--retry", "5", "-C", "-", "-o", path,
                    f"{base}/{urllib.parse.quote(key)}"], check=True)
    if os.path.getsize(path) != size:
        sys.exit(f"크기 불일치: {key}. 다시 실행하면 이어서 받습니다.")
    done += size
    print(f"  [{i}/{len(files)}] {done/1e9:.1f}/{total/1e9:.1f} GB  {key}", flush=True)
PY
  [ "$DRY_RUN" = 1 ] && return
  echo "$want" > "$marker"
  log "eesm19: 완료 ($(du -sh "$target" | cut -f1))"
}

log "DEST=$DEST  datasets=${DATASETS[*]}  DRY_RUN=$DRY_RUN"
[ "$DRY_RUN" = 1 ] || { mkdir -p "$DEST"; df -h "$DEST" | tail -1; }

for d in "${DATASETS[@]}"; do
  case "$d" in
    wesad)     fetch_zip wesad "$WESAD_URL" "$DEST/wesad" ;;
    realworld) fetch_zip realworld "$REALWORLD_URL" "$DEST/realworld2016" ;;
    bid)
      fetch_zip bid "$BID_URL" "$DEST/multinight_hr_acc"
      if [ "$DRY_RUN" != 1 ] && [ ! -f "$DEST/multinight_hr_acc/.sha256_ok" ]; then
        log "bid: SHA256 검증"
        (cd "$DEST/multinight_hr_acc/$BID_DIR" && sha256sum --quiet -c SHA256SUMS.txt) \
          && touch "$DEST/multinight_hr_acc/.sha256_ok" && log "bid: SHA256 OK"
      fi ;;
    eesm19)    fetch_eesm19 ;;
    *) echo "알 수 없는 데이터셋: $d (wesad, realworld, bid, eesm19 중에서)"; exit 2 ;;
  esac
done
log "끝"
