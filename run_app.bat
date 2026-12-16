@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
call start_qdrant.bat || exit /b 1
".venv-data\Scripts\python.exe" -c "import fastapi, langchain_qdrant" 2>nul || ".venv-data\Scripts\python.exe" -m pip install -q -r requirements.txt
echo Starting HR CV Assistant... the browser opens in a few seconds. Close this window to stop.
start "" cmd /c "timeout /t 12 >nul & start http://localhost:8000"
".venv-data\Scripts\python.exe" -m src.api.main
pause
