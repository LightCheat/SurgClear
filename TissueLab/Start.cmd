@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=%CD%\.venv\Scripts\python.exe"
"%PY%" -c "import flask, jwt, requests, cryptography, cv2, PIL, numpy, scipy, skimage" >nul 2>&1
if errorlevel 1 (
  echo This Python environment needs dependencies. Run Setup.cmd first.
  pause
  exit /b 1
)
"%PY%" -u server.py %*
if errorlevel 1 pause

