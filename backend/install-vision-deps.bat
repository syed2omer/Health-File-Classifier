@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First run start-backend.bat so the project virtual environment is created.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install -r vision-requirements.txt
if errorlevel 1 (
  echo Vision dependency installation failed. Check the message above and your internet connection.
  pause
  exit /b 1
)
echo Scan CNN dependencies are installed.
pause