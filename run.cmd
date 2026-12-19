@echo off
rem Nexora backend, live mode: real camera frames through the real models.
setlocal
cd /d "%~dp0"
rem The check runs the interpreter instead of looking for the file: a .venv copied from another
rem computer still has python.exe but cannot start. Re-creating it in place keeps the packages.
".venv\Scripts\python.exe" -c "" >nul 2>nul
if errorlevel 1 (
  py -3.12 -m venv .venv 2>nul || python -m venv .venv || goto :nopython
)
".venv\Scripts\python.exe" -c "import torch, ultralytics, easyocr, fastapi, uvicorn" 2>nul
if errorlevel 1 (
  echo Installing the vision libraries. This is needed once and takes several minutes.
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :nopip
)
set ENVFILE=
if exist ".env" set ENVFILE=--env-file .env
rem Live mode even if this window still has DEMO_MODE set from an earlier demo.
set DEMO_MODE=false
echo.
echo Nexora is starting in LIVE mode.
echo   On this computer:        http://localhost:8000
echo   Phone or Android app:    http://YOUR-COMPUTER-IP:8000   [find the IP with: ipconfig]
echo The models take about a minute to load. Press Ctrl+C to stop.
echo.
".venv\Scripts\python.exe" -m uvicorn server.main:app --host 0.0.0.0 --port 8000 %ENVFILE%
exit /b %errorlevel%

:nopython
echo Python was not found. Install Python 3.12 from https://www.python.org/downloads/ and run this file again.
exit /b 1

:nopip
echo The libraries could not be installed. Check the internet connection and run this file again.
exit /b 1
