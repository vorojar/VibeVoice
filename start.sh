#!/usr/bin/env bash
# VibeVoice one-click start (macOS / Linux)
# Shows a preflight report first (Python / GPU / disk / model checklist),
# asks for confirmation before downloading anything, then installs,
# downloads missing models with progress, starts server, opens browser.
set -e
cd "$(dirname "$0")"

# name|purpose|approx size GB
MODELS=(
  "Qwen3-TTS-12Hz-1.7B-CustomVoice|Preset voices (9 built-in)|4.3"
  "Qwen3-TTS-12Hz-1.7B-VoiceDesign|Voice design from text description|4.3"
  "Qwen3-TTS-12Hz-1.7B-Base|Voice cloning from reference audio|4.3"
)
PORT="${VIBEVOICE_PORT:-8001}"

echo "=================================================="
echo " VibeVoice preflight check"
echo "=================================================="

# --- Python ---
PY=""
for cand in python3.12 python3.11 python3.10 python3 python; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' 2>/dev/null; then
      PY="$cand"; break
    fi
  fi
done
if [ -z "$PY" ]; then
  echo " Python   : NOT FOUND (need 3.10+)"
  echo "            Install from https://www.python.org/downloads/ and re-run."
  exit 1
fi
echo " Python   : $($PY --version)  [OK]"

# --- GPU ---
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)
  echo " GPU      : $GPU  [OK, 8 GB+ VRAM recommended]"
elif [ "$(uname)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
  echo " GPU      : Apple Silicon (MPS)  [OK]"
else
  echo " GPU      : No NVIDIA GPU detected  [WARNING]"
  echo "            VibeVoice will run on CPU and be VERY slow."
  echo "            Recommended: NVIDIA GPU with 8 GB+ VRAM."
fi

# --- Disk ---
DISK=$(df -h . | awk 'NR==2 {print $4}')
echo " Disk free: $DISK (models need ~13 GB, dependencies several GB more)"

# --- Dependencies status ---
if [ -x ".venv/bin/python" ] && .venv/bin/python -c 'import fastapi, uvicorn, qwen_tts, modelscope' >/dev/null 2>&1; then
  DEPS_OK=1; echo " Deps     : already installed  [skip]"
else
  DEPS_OK=0; echo " Deps     : not installed yet (PyTorch etc., several GB download)"
fi

# --- Model checklist ---
echo "--------------------------------------------------"
echo " Models (3 total):"
MISSING=()
TOTAL_DL=0
for entry in "${MODELS[@]}"; do
  IFS='|' read -r name purpose size <<< "$entry"
  if [ -f "models/$name/config.json" ]; then
    printf "  [x] %-38s %s GB  already downloaded - skip\n" "$name" "$size"
    printf "      %s\n" "$purpose"
  else
    printf "  [ ] %-38s %s GB  MISSING - will download\n" "$name" "$size"
    printf "      %s\n" "$purpose"
    MISSING+=("$name")
    TOTAL_DL=$(awk "BEGIN {print $TOTAL_DL + $size}")
  fi
done
echo "--------------------------------------------------"
if [ ${#MISSING[@]} -eq 0 ] && [ "$DEPS_OK" = "1" ]; then
  echo " Everything is ready. Nothing to download."
else
  echo " To download: ${#MISSING[@]} model(s), approx ${TOTAL_DL} GB$([ "$DEPS_OK" = "0" ] && echo ' + dependencies')"
  echo " Downloads are resumable: if interrupted, re-run this script."
  printf " Proceed? Type yes to continue: "
  read -r ANSWER
  case "$ANSWER" in
    yes|YES|y|Y) ;;
    *) echo " Cancelled. Nothing was downloaded."; exit 0 ;;
  esac
fi
echo "=================================================="

# --- venv ---
if [ ! -x ".venv/bin/python" ]; then
  echo "[1/3] Creating virtual environment .venv"
  "$PY" -m venv .venv
else
  echo "[1/3] Virtual environment exists - skip"
fi
VPY=".venv/bin/python"

# --- dependencies ---
if [ "$DEPS_OK" = "0" ]; then
  echo "[2/3] Installing dependencies (progress below)..."
  "$VPY" -m pip install --upgrade pip
  "$VPY" -m pip install -r requirements.txt
else
  echo "[2/3] Dependencies already installed - skip"
fi

# --- models ---
if [ ${#MISSING[@]} -eq 0 ]; then
  echo "[3/3] All 3 models present - skip"
else
  i=0
  for m in "${MISSING[@]}"; do
    i=$((i+1))
    echo "[3/3] Downloading model $i/${#MISSING[@]}: $m (progress below, resumable)"
    "$VPY" -c "from modelscope import snapshot_download; snapshot_download('Qwen/$m', local_dir='models/$m')"
    echo "      Done: $m"
  done
fi

# --- start ---
echo "=================================================="
echo " Starting VibeVoice at http://localhost:$PORT (Ctrl+C to stop)"
echo "=================================================="
( sleep 3
  if command -v open >/dev/null 2>&1; then open "http://localhost:$PORT";
  elif command -v xdg-open >/dev/null 2>&1; then xdg-open "http://localhost:$PORT"; fi
) &
exec "$VPY" api_server.py
