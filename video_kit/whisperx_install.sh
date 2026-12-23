#!/usr/bin/env bash
# whisperx_install.sh — WhisperX 를 **격리된 가상환경(venv)** 에 안전하게 설치하는 스크립트.
#
#   bash whisperx_install.sh --check      # 이 환경에서 설치가 안전한지 점검만
#   bash whisperx_install.sh --install    # 격리 venv(.venv_whisperx)에 CPU 전용 torch + whisperx 설치
#   bash whisperx_install.sh --install --dry-run   # 실행할 명령만 출력
#   bash whisperx_install.sh --colab      # 무료 Colab(GPU T4) 설치 셀 출력
#
# 원칙: 시스템 파이썬(/usr/local)은 건드리지 않는다. PyPI 기본 torch(≈0.9GB + CUDA 라이브러리)가 아니라
#       PyTorch CPU 인덱스(https://download.pytorch.org/whl/cpu)의 torch/torchaudio 만 설치한다.
#       /tmp 가 작은 환경(tmpfs)을 피해 TMPDIR 을 venv 옆 .pip_tmp 로 지정한다.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${WHISPERX_VENV:-$HERE/.venv_whisperx}"
TMPDIR_INSTALL="${TMPDIR_INSTALL:-$HERE/.pip_tmp}"
TORCH_CPU_INDEX="https://download.pytorch.org/whl/cpu"

usage() {
  sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
}

check_env() {
  echo "== whisperx 환경 점검 =="
  echo "python : $(command -v python3 || true) $(python3 --version 2>&1 || true)"
  echo "cpus   : $(nproc 2>/dev/null || echo '?')"
  if [ -r /proc/meminfo ]; then
    awk '/MemTotal/{printf "RAM    : %.1f GB total", $2/1048576} /MemAvailable/{printf " · %.1f GB available\n", $2/1048576}' /proc/meminfo
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "GPU    : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  else
    echo "GPU    : 없음 (CPU-only)"
  fi
  df -h "$HERE" 2>/dev/null | awk 'NR==2{print "disk   : "$4" free on "$6}'
  df -h /tmp 2>/dev/null | awk 'NR==2{print "/tmp   : "$4" free ("$2" total)"}'
  python3 - <<'PY' 2>/dev/null || true
import importlib.util, os
mem={}
for l in open('/proc/meminfo'):
    k,v=l.split(':',1); p=v.split()
    if p and p[0].replace('.','',1).isdigit(): mem[k]=float(p[0])/1048576
ram=mem.get('MemTotal',0); has_gpu=os.system('command -v nvidia-smi >/dev/null 2>&1')==0
torch=importlib.util.find_spec('torch') is not None
wx=importlib.util.find_spec('whisperx') is not None
risky=[]
if not has_gpu: risky.append('GPU 없음')
if ram and ram<8: risky.append(f'RAM {ram:.1f}GB<8GB')
print('torch  :', 'installed' if torch else 'not installed', '· whisperx:', 'installed' if wx else 'not installed')
print('판단   :', 'OK (설치 가능)' if (has_gpu and ram>=8) else '과도 → Colab GPU 권장 (그래도 격리 venv 설치는 --install 로 가능)')
if risky: print('위험   :', ', '.join(risky))
PY
}

install_venv() {
  local dry="${1:-0}"
  local py="${PYTHON:-python3}"
  echo "== WhisperX 격리 venv 설치 =="
  echo "venv     : $VENV"
  echo "TMPDIR   : $TMPDIR_INSTALL"
  echo "torch idx: $TORCH_CPU_INDEX (CPU 전용 휠)"
  echo "예상 용량: venv 약 2.5~4GB · RAM 8GB 이상 권장 · GPU 있으면 더 빠름"
  local cmds=(
    "$py -m venv \"$VENV\""
    "mkdir -p \"$TMPDIR_INSTALL\""
    "\"$VENV/bin/python\" -m pip install --upgrade pip wheel"
    "TMPDIR=\"$TMPDIR_INSTALL\" \"$VENV/bin/pip\" install torch torchaudio --index-url $TORCH_CPU_INDEX"
    "TMPDIR=\"$TMPDIR_INSTALL\" \"$VENV/bin/pip\" install whisperx"
    "\"$VENV/bin/python\" -c \"import torch, whisperx; print('torch', torch.__version__, 'whisperx', getattr(whisperx,'__version__','ok'))\""
  )
  if [ "$dry" = "1" ]; then
    printf '[dry-run] %s\n' "${cmds[@]}"
    echo
    echo "실행하지 않았습니다. 실제 설치: bash \"$0\" --install"
    return 0
  fi
  "$py" -m venv "$VENV"
  mkdir -p "$TMPDIR_INSTALL"
  "$VENV/bin/python" -m pip install --upgrade pip wheel
  TMPDIR="$TMPDIR_INSTALL" "$VENV/bin/pip" install torch torchaudio --index-url "$TORCH_CPU_INDEX"
  TMPDIR="$TMPDIR_INSTALL" "$VENV/bin/pip" install whisperx
  "$VENV/bin/python" -c "import torch, whisperx; print('torch', torch.__version__, 'whisperx', getattr(whisperx,'__version__','ok'))"
  cat <<EOF

설치 완료. 사용법(시스템 파이썬 환경은 그대로):
  PYTHONPATH="$HERE/.." "$VENV/bin/python" -m video_kit.whisperx_align_kit --backend whisperx -i video.mp4 --language ko --out-dir out
또는 venv python 으로 직접 실행. (venv 경로는 파이썬 모듈이 아니므로 sys.path 에 video_kit 의 부모 폴더를 넣어야 한다)
EOF
}

colab_cells() {
  cat <<'EOF'
# ── Google Colab 무료 GPU(T4) 셀 ─────────────────────────────────────────────
# 1) GPU 확인
!nvidia-smi -L

# 2) WhisperX 설치 (Colab 은 torch CUDA 가 이미 설치돼 있어 whisperx 만 추가)
!pip install -q whisperx

# 3) video_kit 가져오기 — 이 저장소를 클론하거나 Drive 에 올린 압축 파일을 풀기
!git clone -q https://github.com/<your-account>/<repo>.git /content/repo
#   또는: from google.colab import drive; drive.mount('/content/drive')
#         !unzip -q -o "/content/drive/MyDrive/video_kit.zip" -d /content/

# 4) 단어 단위 정렬 (wav2vec2 강제 정렬, 단어 점수 포함)
%cd /content/repo
!python -m video_kit.whisperx_align_kit \
  -i "/content/drive/MyDrive/videos/example.mp4" \
  --backend whisperx --model small --language ko \
  --out-dir /content/drive/MyDrive/videos/align_out \
  --formats json srt ass --srt-mode both

# 5) 결과: example.words.json / example.srt / example.words.srt / example.ass
#    9:16 숏폼 자막 스타일 기본값(PlayRes 1080x1920 · 흰 글씨 · 검정 외곽선)
#    다른 스타일: --ass-font "Noto Sans KR" --ass-fontsize 72 --ass-margin-v 260
EOF
}

case "${1:-}" in
  --check) check_env ;;
  --install)
    if [ "${2:-}" = "--dry-run" ]; then install_venv 1; else install_venv 0; fi
    ;;
  --dry-run) install_venv 1 ;;
  --colab) colab_cells ;;
  -h|--help|"") usage ;;
  *) echo "알 수 없는 옵션: $1" >&2; usage; exit 2 ;;
esac
