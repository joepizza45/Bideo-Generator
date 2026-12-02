@echo off
rem Start the Bideo studio and open it in your browser. Extra flags are passed through.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  call install.bat nopause
  if errorlevel 1 (
    pause
    exit /b 1
  )
)
.venv\Scripts\python.exe -m bideo serve --open %*
pause
