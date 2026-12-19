@echo off
rem Nexora backend, DEMO mode: replays recorded detector output from demo\scenes.json.
rem The web page needs no camera, no models and no internet. The app always says it is a demo.
setlocal
cd /d "%~dp0"
rem The check runs the interpreter instead of looking for the file: a .venv copied from another
rem computer still has python.exe but cannot start. Re-creating it in place keeps the packages.
".venv\Scripts\python.exe" -c "" >nul 2>nul
if errorlevel 1 (
  py -3.12 -m venv .venv 2>nul || python -m venv .venv || goto :nopython
)
".venv\Scripts\python.exe" -c "import fastapi, uvicorn, cv2, numpy, python_multipart, PIL" 2>nul
if errorlevel 1 (
  echo Installing the small set of libraries demo mode needs. This is needed once.
  ".venv\Scripts\python.exe" -m pip install -r requirements-demo.txt || goto :nopip
)
set ENVFILE=
if exist ".env" set ENVFILE=--env-file .env
rem Set here, so it wins over any DEMO_MODE line in .env.
set DEMO_MODE=true
echo.
echo Nexora is starting in DEMO mode: recorded scenes, not the live camera.
echo   On this computer:   http://localhost:8000
echo   On a phone:         http://YOUR-COMPUTER-IP:8000   [find the IP with: ipconfig]
echo   Android app:        it has its own offline demo. Say "demo mode on". No server is needed.
echo Press Ctrl+C to stop.
echo.
".venv\Scripts\python.exe" -m uvicorn server.main:app --host 0.0.0.0 --port 8000 %ENVFILE%
exit /b %errorlevel%

:nopython
echo Python was not found. Install Python 3.12 from https://www.python.org/downloads/ and run this file again.
exit /b 1

:nopip
echo The libraries could not be installed. Check the internet connection and run this file again.
exit /b 1
