@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python src\main.py --config config\config.yaml >> logs\scheduler.log 2>&1
