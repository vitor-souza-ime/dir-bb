@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" py -3.11 -m venv .venv
".venv\Scripts\python.exe" -m pip install -r requirements.txt pyscipopt
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m unittest discover -s tests -p test_final_protocol.py -v
exit /b %errorlevel%
