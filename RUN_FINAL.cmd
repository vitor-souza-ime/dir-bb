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
".venv\Scripts\python.exe" -c "import numpy, scipy, matplotlib; assert (numpy.__version__,scipy.__version__,matplotlib.__version__)==('2.3.5','1.17.0','3.10.8')" >nul 2>&1
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" final_benchmark.py %*
if errorlevel 1 goto fail
echo Completed successfully. Review FINAL_BENCHMARK_OK or the dataset preflight message.
exit /b 0
:fail
echo FAILED. Completed checkpoints remain available. Do not report partial results as complete.
exit /b 1
