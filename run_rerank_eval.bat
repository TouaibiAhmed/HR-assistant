@echo off
rem Evaluate cross-encoder reranking (course lab 16) on the 68 questions.
rem First run downloads the reranker model (~470 MB). Output: rerank_log.txt
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=".venv-data\Scripts\python.exe"
call start_qdrant.bat || exit /b 1
echo [1/3] Evaluating vector / bm25 / hybrid / hybrid_rerank (downloads the reranker the first time)...
%PY% -m src.evaluation.run_eval --run_name baseline > rerank_log.txt 2>&1
echo [2/3] Significance test: hybrid vs hybrid_rerank...
%PY% scripts\bootstrap_ci.py --baseline baseline --candidate baseline --baseline_mode hybrid --candidate_mode hybrid_rerank >> rerank_log.txt 2>&1
echo [3/3] Running the tests...
%PY% -m pytest -q >> rerank_log.txt 2>&1
echo.
echo Finished. See rerank_log.txt and results\baseline.md
pause
