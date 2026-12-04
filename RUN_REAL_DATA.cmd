@echo off
setlocal
cd /d "%~dp0"
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MPLBACKEND=Agg
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv
  if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m unittest discover -s tests -v
if errorlevel 1 goto fail
".venv\Scripts\python.exe" real_benchmark.py %*
if errorlevel 1 goto fail
echo Completed successfully. For a benchmark run, see validation_dirbb_real_*.zip.
exit /b 0
:fail
echo FAILED. Review the error above. Do not treat partial results as a completed benchmark.
exit /b 1
