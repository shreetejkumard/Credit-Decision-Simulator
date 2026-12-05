@echo off
cd /d "%~dp0"
start "Credit API (Port 8000)" /D "%~dp0" cmd /k ""%~dp0.venv\Scripts\python.exe" -m uvicorn api:app --host 127.0.0.1 --port 8000"
cd /d "%~dp0frontend"
npm.cmd run dev
