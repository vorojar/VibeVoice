@echo off
rem VibeVoice one-click start (Windows)
rem Shows a preflight report first (Python / GPU / disk / model checklist),
rem asks for confirmation before downloading anything, then installs,
rem downloads missing models with progress, starts server, opens browser.
setlocal enabledelayedexpansion
cd /d "%~dp0"
if not defined VIBEVOICE_PORT set VIBEVOICE_PORT=8001

echo ==================================================
echo  VibeVoice preflight check
echo ==================================================

rem --- Python ---
set PY=
for %%C in (py python python3) do (
  if not defined PY (
    %%C -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul && set PY=%%C
  )
)
if not defined PY (
  echo  Python   : NOT FOUND ^(need 3.10+^)
  echo             Install from https://www.python.org/downloads/
  echo             ^(tick "Add python.exe to PATH"^) and re-run.
  pause
  exit /b 1
)
for /f "delims=" %%V in ('%PY% --version') do echo  Python   : %%V  [OK]

rem --- GPU ---
where nvidia-smi >nul 2>nul
if errorlevel 1 (
  echo  GPU      : No NVIDIA GPU detected  [WARNING]
  echo             VibeVoice will run on CPU and be VERY slow.
  echo             Recommended: NVIDIA GPU with 8 GB+ VRAM.
) else (
  for /f "delims=" %%G in ('nvidia-smi --query-gpu^=name^,memory.total --format^=csv^,noheader') do echo  GPU      : %%G  [OK, 8 GB+ VRAM recommended]
)

rem --- Disk ---
for /f "delims=" %%D in ('powershell -NoProfile -Command "[math]::Round((Get-PSDrive -Name $PWD.Drive.Name).Free/1GB,1)"') do echo  Disk free: %%D GB ^(models need ~13 GB, dependencies several GB more^)

rem --- Dependencies status ---
set DEPS_OK=0
if exist ".venv\Scripts\python.exe" (
  .venv\Scripts\python.exe -c "import fastapi, uvicorn, qwen_tts, modelscope" >nul 2>nul && set DEPS_OK=1
)
if "%DEPS_OK%"=="1" (
  echo  Deps     : already installed  [skip]
) else (
  echo  Deps     : not installed yet ^(PyTorch etc., several GB download^)
)

rem --- Model checklist ---
echo --------------------------------------------------
echo  Models ^(3 total^):
set MISSING_COUNT=0
call :check_model Qwen3-TTS-12Hz-1.7B-CustomVoice "Preset voices (9 built-in)"
call :check_model Qwen3-TTS-12Hz-1.7B-VoiceDesign "Voice design from text description"
call :check_model Qwen3-TTS-12Hz-1.7B-Base "Voice cloning from reference audio"
echo --------------------------------------------------

if "%MISSING_COUNT%"=="0" if "%DEPS_OK%"=="1" (
  echo  Everything is ready. Nothing to download.
  goto :proceed
)
set /a TOTAL_GB=%MISSING_COUNT%*43/10
echo  To download: %MISSING_COUNT% model^(s^), approx %TOTAL_GB% GB + dependencies if missing.
echo  Downloads are resumable: if interrupted, re-run this script.
set /p ANSWER= Proceed? Type yes to continue: 
if /i not "%ANSWER%"=="yes" if /i not "%ANSWER%"=="y" (
  echo  Cancelled. Nothing was downloaded.
  pause
  exit /b 0
)

:proceed
echo ==================================================

rem --- venv ---
if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creating virtual environment .venv
  %PY% -m venv .venv || goto :fail
) else (
  echo [1/3] Virtual environment exists - skip
)
set VPY=.venv\Scripts\python.exe

rem --- dependencies ---
if "%DEPS_OK%"=="0" (
  echo [2/3] Installing dependencies ^(progress below^)...
  %VPY% -m pip install --upgrade pip || goto :fail
  %VPY% -m pip install -r requirements.txt || goto :fail
) else (
  echo [2/3] Dependencies already installed - skip
)

rem --- models ---
if "%MISSING_COUNT%"=="0" (
  echo [3/3] All 3 models present - skip
) else (
  set IDX=0
  call :download_model Qwen3-TTS-12Hz-1.7B-CustomVoice
  call :download_model Qwen3-TTS-12Hz-1.7B-VoiceDesign
  call :download_model Qwen3-TTS-12Hz-1.7B-Base
)

rem --- start ---
echo ==================================================
echo  Starting VibeVoice at http://localhost:%VIBEVOICE_PORT% ^(close this window to stop^)
echo ==================================================
start "" /b cmd /c "timeout /t 3 >nul & start http://localhost:%VIBEVOICE_PORT%"
%VPY% api_server.py
goto :eof

:check_model
if exist "models\%~1\config.json" (
  echo   [x] %~1  4.3 GB  already downloaded - skip
  echo       %~2
) else (
  echo   [ ] %~1  4.3 GB  MISSING - will download
  echo       %~2
  set /a MISSING_COUNT+=1
)
goto :eof

:download_model
if exist "models\%~1\config.json" goto :eof
set /a IDX+=1
echo [3/3] Downloading model !IDX!/%MISSING_COUNT%: %~1 ^(progress below, resumable^)
%VPY% -c "from modelscope import snapshot_download; snapshot_download('Qwen/%~1', local_dir='models/%~1')" || goto :fail
echo       Done: %~1
goto :eof

:fail
echo [ERROR] Something failed above. Fix it and re-run start.bat - finished steps are skipped.
pause
exit /b 1
