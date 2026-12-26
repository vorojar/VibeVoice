@echo off
rem VibeVoice one-click start (Windows)
rem Checks Python 3.10+, creates .venv, installs requirements,
rem downloads models on first run, starts server and opens browser.
setlocal
cd /d "%~dp0"
if not defined VIBEVOICE_PORT set VIBEVOICE_PORT=8001

rem --- find Python 3.10+ ---
set PY=
for %%C in (py python python3) do (
  if not defined PY (
    %%C -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul && set PY=%%C
  )
)
if not defined PY (
  echo [ERROR] Python 3.10+ not found. Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^) and re-run.
  pause
  exit /b 1
)
for /f "delims=" %%V in ('%PY% --version') do echo [OK] Using %%V

rem --- venv ---
if not exist ".venv\Scripts\python.exe" (
  echo [..] Creating virtual environment .venv
  %PY% -m venv .venv || goto :fail
)
set VPY=.venv\Scripts\python.exe

rem --- dependencies (skip if already installed) ---
%VPY% -c "import fastapi, uvicorn, qwen_tts, modelscope" >nul 2>nul
if errorlevel 1 (
  echo [..] Installing dependencies ^(first run, several GB with PyTorch - please wait^)
  %VPY% -m pip install --upgrade pip || goto :fail
  %VPY% -m pip install -r requirements.txt || goto :fail
) else (
  echo [OK] Dependencies already installed
)

rem --- models (first run downloads ~13 GB total; modelscope resumes interrupted downloads) ---
for %%M in (Qwen3-TTS-12Hz-1.7B-CustomVoice Qwen3-TTS-12Hz-1.7B-VoiceDesign Qwen3-TTS-12Hz-1.7B-Base) do (
  if exist "models\%%M\config.json" (
    echo [OK] Model present: %%M
  ) else (
    echo [..] Downloading %%M ^(resumable - re-run this script to continue if interrupted^)
    %VPY% -c "from modelscope import snapshot_download; snapshot_download('Qwen/%%M', local_dir='models/%%M')" || goto :fail
  )
)

rem --- start server + open browser ---
echo [OK] Starting VibeVoice at http://localhost:%VIBEVOICE_PORT% (close this window to stop)
start "" /b cmd /c "timeout /t 3 >nul & start http://localhost:%VIBEVOICE_PORT%"
%VPY% api_server.py
goto :eof

:fail
echo [ERROR] Something failed above. Fix it and re-run start.bat - finished steps are skipped.
pause
exit /b 1
