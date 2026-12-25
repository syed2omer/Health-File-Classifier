@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First run start-backend.bat so the project virtual environment is created.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" train_modality_model.py
if errorlevel 1 (
  echo CNN training failed. Check the message above.
  pause
  exit /b 1
)
pause