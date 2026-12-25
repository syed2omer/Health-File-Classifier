@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found. Run start-backend.bat once to install Python packages.
  pause
  exit /b 1
)

".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed

".venv\Scripts\python.exe" train_model.py
if errorlevel 1 goto training_failed

echo Training finished. Restart the Python backend to load the new model.
pause
exit /b 0

:training_failed
echo Training stopped. Read the message above, check the CSV labels, and retry.
pause
exit /b 1

:failed
echo Could not install training packages. Check your internet connection.
pause
exit /b 1
