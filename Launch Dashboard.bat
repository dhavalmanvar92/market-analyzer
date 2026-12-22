@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found at ".venv\Scripts\python.exe".
    echo Please run: python -m venv .venv ^&^& .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

netstat -ano | findstr ":8501 " | findstr "LISTENING" >nul 2>&1
if %errorlevel%==0 (
    start "" "http://localhost:8501"
    exit /b 0
)

start "Share Analyzer Server" /min "%~dp0.venv\Scripts\python.exe" -m streamlit run "%~dp0app.py" --server.port 8501 --server.headless true
timeout /t 3 /nobreak >nul
start "" "http://localhost:8501"
exit /b 0
