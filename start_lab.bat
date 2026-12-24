@echo off
rem Double-click: starts the trained solver and opens the cube lab. Close this window to stop it.
cd /d "%~dp0"
if not exist C:\venvs\cube\Scripts\python.exe (
  echo The Python environment is missing. Run setup.ps1 first.
  pause
  exit /b 1
)
C:\venvs\cube\Scripts\python.exe app.py %*
if errorlevel 1 pause
