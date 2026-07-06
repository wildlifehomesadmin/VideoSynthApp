@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python -m src.clip_detector.run --config config\config.yaml >> logs\scheduler.log 2>&1
