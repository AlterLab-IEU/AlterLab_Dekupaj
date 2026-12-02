@echo off
rem DEKUPAJ (AlterLab) - start the bench on http://127.0.0.1:8790
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
start "" http://127.0.0.1:8790
.venv\Scripts\python.exe server.py
