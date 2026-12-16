@echo off
cd /d "%~dp0"
docker info >nul 2>&1
if errorlevel 1 (
  echo Docker is not running. Start Docker Desktop, wait for "Engine running", then run this again.
  pause
  exit /b 1
)
docker compose up -d
echo.
echo Qdrant is running. Dashboard: http://localhost:6333/dashboard
