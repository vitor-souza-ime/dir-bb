@echo off
setlocal
cd /d "%~dp0"
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MPLBACKEND=Agg
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
  echo Run RUN_FINAL.cmd and INSTALL_CONIC.cmd first.
  exit /b 1
)
".venv\Scripts\python.exe" conic_supplement.py %*
exit /b %errorlevel%
