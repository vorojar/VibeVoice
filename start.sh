#!/usr/bin/env bash
# VibeVoice one-click start (macOS / Linux)
# Checks Python 3.10+, creates .venv, installs requirements,
# downloads models on first run, starts server and opens browser.
set -e
cd "$(dirname "$0")"

MODELS=(
  "Qwen3-TTS-12Hz-1.7B-CustomVoice"
  "Qwen3-TTS-12Hz-1.7B-VoiceDesign"
  "Qwen3-TTS-12Hz-1.7B-Base"
)
PORT="${VIBEVOICE_PORT:-8001}"

# --- find Python 3.10+ ---
PY=""
for cand in python3.12 python3.11 python3.10 python3 python; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' 2>/dev/null; then
      PY="$cand"; break
    fi
  fi
done
if [ -z "$PY" ]; then
  echo "[ERROR] Python 3.10+ not found. Install it from https://www.python.org/downloads/ and re-run."
  exit 1
fi
echo "[OK] Using $($PY --version)"

# --- venv ---
if [ ! -x ".venv/bin/python" ]; then
  echo "[..] Creating virtual environment .venv"
  "$PY" -m venv .venv
fi
VPY=".venv/bin/python"

# --- dependencies (skip if already installed) ---
if ! "$VPY" -c 'import fastapi, uvicorn, qwen_tts, modelscope' >/dev/null 2>&1; then
  echo "[..] Installing dependencies (first run, several GB with PyTorch - please wait)"
  "$VPY" -m pip install --upgrade pip
  "$VPY" -m pip install -r requirements.txt
else
  echo "[OK] Dependencies already installed"
fi

# --- models (first run downloads ~13 GB total; modelscope resumes interrupted downloads) ---
for m in "${MODELS[@]}"; do
  if [ -f "models/$m/config.json" ]; then
    echo "[OK] Model present: $m"
  else
    echo "[..] Downloading $m (resumable - re-run this script to continue if interrupted)"
    "$VPY" -m modelscope.cli.cli download --model "Qwen/$m" --local_dir "models/$m" \
      || "$VPY" -c "from modelscope import snapshot_download; snapshot_download('Qwen/$m', local_dir='models/$m')"
  fi
done

# --- start server + open browser ---
echo "[OK] Starting VibeVoice at http://localhost:$PORT (Ctrl+C to stop)"
( sleep 3
  if command -v open >/dev/null 2>&1; then open "http://localhost:$PORT";
  elif command -v xdg-open >/dev/null 2>&1; then xdg-open "http://localhost:$PORT"; fi
) &
exec "$VPY" api_server.py
