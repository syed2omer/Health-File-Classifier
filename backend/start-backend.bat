@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if not errorlevel 1 (
  py -3 --version >nul 2>nul
  if errorlevel 1 goto python_command
  set "PYTHON=py -3"
  goto setup
)

:python_command
where python >nul 2>nul
if errorlevel 1 (
  echo Python 3.9 or newer is required. Install Python and select "Add Python to PATH", then retry.
  pause
  exit /b 1
)
set "PYTHON=python"

:setup
if not exist ".venv\Scripts\python.exe" (
  %PYTHON% -m venv .venv
  if errorlevel 1 goto failed
)

".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed

".venv\Scripts\python.exe" main.py
pause
exit /b 0

:failed
echo Python backend setup failed. Check Python installation and internet connection.
pause
exit /b 1
