@echo off
rem Runs the whole project: Docker + Qdrant, installation, indexing (first time only), web app.
rem   run.bat        web app at http://localhost:8000
rem   run.bat eval   tests and answer benchmark
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set "PYTHONPATH=%~dp0src"

if not exist .env (
  copy .env.example .env >nul
  echo Add your GROQ_API_KEY or GEMINI_API_KEY and the matching LLM_PROVIDER to the .env file that opens, save it, then run this again.
  start "" notepad .env
  goto stop
)

docker info >nul 2>&1
if errorlevel 1 (
  echo Docker is not running. Start Docker Desktop, wait for "Engine running", then run this again.
  goto stop
)
docker compose up -d
if errorlevel 1 goto stop

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv-data\Scripts\python.exe"
if exist "%PY%" goto packages
echo Creating the Python environment...
python -m venv .venv
set "PY=.venv\Scripts\python.exe"

:packages
"%PY%" -c "import fastapi, langchain_qdrant, langchain_huggingface, fastembed, pymupdf" 2>nul
if not errorlevel 1 goto data
echo Installing the packages (several minutes the first time)...
"%PY%" -m pip install -q -r requirements.txt
if errorlevel 1 goto stop

:data
if exist data\subset\manifest.csv goto index
echo Downloading the CV dataset...
"%PY%" -m hr_assistant.ingestion.download
if errorlevel 1 goto stop
"%PY%" -m hr_assistant.ingestion.subset
if errorlevel 1 goto stop

:index
"%PY%" -m hr_assistant.ingestion.ingest_all --if_empty
if errorlevel 1 goto stop
if /i "%~1"=="eval" goto eval

echo Starting the web app. The browser opens when it is ready. Close this window to stop.
"%PY%" -m hr_assistant.api.main --open
goto stop

:eval
"%PY%" -m pytest -q
"%PY%" -m hr_assistant.eval.generation

:stop
pause
