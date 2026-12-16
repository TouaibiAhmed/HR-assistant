@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
echo Fine-tuning pipeline running. Progress is written to finetune_log.txt
echo Training on Kaggle takes about 30-60 minutes. Leave this window open.
".venv-data\Scripts\python.exe" scripts\finetune_pipeline.py > finetune_log.txt 2>&1
echo Finished. >> finetune_log.txt
echo Finished - see finetune_log.txt and results\comparison.md
pause
