@echo off
setlocal
cd /d "%~dp0"

set "PYTHON="
set "TRAINING_PY=%~dp0.venv_training\Scripts\python.exe"
set "BACKEND_PY=%~dp0.venv\Scripts\python.exe"

if exist "%TRAINING_PY%" (
    "%TRAINING_PY%" -c "import fastapi, torch" >nul 2>&1
    if not errorlevel 1 set "PYTHON=%TRAINING_PY%"
)

if not defined PYTHON (
    if exist "%BACKEND_PY%" set "PYTHON=%BACKEND_PY%"
)

if not defined PYTHON (
    echo ERROR: Neither .venv_training nor .venv contains a Python executable.
    exit /b 1
)

echo Selected Python: "%PYTHON%"
"%PYTHON%" -c "import fastapi, uvicorn" >nul 2>&1
if errorlevel 1 (
    echo ERROR: The selected environment must include FastAPI and Uvicorn.
    exit /b 1
)

"%PYTHON%" -c "import torch; print('CUDA available:', torch.cuda.is_available())" 2>nul
if errorlevel 1 echo CUDA available: unavailable (PyTorch is missing from this environment).

"%PYTHON%" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
