@echo off
rem One-time setup for Windows: creates .venv and installs Bideo + the AI engine.
rem Set TORCH_INDEX_URL first to pick another CUDA build of PyTorch.
setlocal
cd /d "%~dp0"

set "PY=python"
where py >nul 2>nul
if not errorlevel 1 set "PY=py -3"

%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if errorlevel 1 (
  echo Bideo needs Python 3.10 or newer. Get it from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during setup.
  goto :fail
)

if not exist .venv\Scripts\python.exe (
  %PY% -m venv .venv
  if errorlevel 1 goto :fail
)
set "VPY=.venv\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip >nul

where nvidia-smi >nul 2>nul
if errorlevel 1 goto :nogpu

if "%TORCH_INDEX_URL%"=="" set "TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128"
echo Installing PyTorch with CUDA from %TORCH_INDEX_URL% ...
"%VPY%" -m pip install torch --index-url %TORCH_INDEX_URL%
if errorlevel 1 goto :fail
"%VPY%" -m pip install -r requirements-ai.txt
if errorlevel 1 goto :fail
goto :done

:nogpu
echo No NVIDIA GPU found, so only the app (Preview mode) is installed.
echo For real AI video without a GPU, use the free Colab/Kaggle notebook (see README).
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 goto :fail

:done
echo.
echo Done! Double-click start.bat to launch Bideo.
if "%~1"=="" pause
exit /b 0

:fail
echo.
echo Installation failed - see the messages above.
if "%~1"=="" pause
exit /b 1
