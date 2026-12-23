@echo off
setlocal
cd /d "%~dp0"
if not exist .cache mkdir .cache
set "TEMP=%CD%\.cache"
set "TMP=%TEMP%"
set "HF_HOME=%TEMP%\huggingface"
set "TORCH_HOME=%TEMP%\torch"
set "MPLCONFIGDIR=%TEMP%\matplotlib"
set PYTHONDONTWRITEBYTECODE=1
if /i "%~1"=="--demo" (
  set "GREENWISE_VISION_DIR="
  echo GreenWise http://127.0.0.1:7383/
  bun --no-env-file server.js --demo
) else (
  echo GreenWise http://127.0.0.1:7381/
  bun server.js
)
if errorlevel 1 pause
