@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
call start_qdrant.bat || exit /b 1
echo Ingestion running... output is written to ingest_log.txt (this window closes when done)
".venv-data\Scripts\python.exe" scripts\ingest_all.py > ingest_log.txt 2>&1
echo Done. >> ingest_log.txt
