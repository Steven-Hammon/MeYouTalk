@echo off
rem MeYouTalk setup: Python, its packages and the word aligner, all inside this folder.
rem Safe to run again: finished parts are skipped. Optional: setup.bat --accept-licences
setlocal
cd /d "%~dp0"
title MeYouTalk setup
echo.
echo  ==== MeYouTalk setup ====
echo  This downloads about 5 GB the first time (Python packages with PyTorch, and the word aligner).
echo  Before downloading the models it lists them and asks you to agree to their licences (1) or stop (2).
echo.

where uv >nul 2>nul && goto :have_uv
echo [setup] Installing uv (the Python package manager)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul || (echo Could not install uv. Install it from https://docs.astral.sh/uv/ and run setup again. & goto :fail)
:have_uv

set "UV_PYTHON_INSTALL_DIR=%~dp0.python"
set "UV_PYTHON_INSTALL_REGISTRY=0"
if exist ".venv\Scripts\python.exe" goto :have_venv
echo [setup] Making the Python environment...
uv venv --managed-python --python 3.12 .venv || goto :fail
:have_venv
echo [setup] Installing the packages (PyTorch with CUDA is about 3 GB)...
uv pip install --python .venv torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 || goto :fail
uv pip install --python .venv -r requirements.txt || goto :fail

".venv\Scripts\python.exe" tools\setup_models.py %* || goto :fail

echo.
echo  ==== Ready ====
echo  Talk.bat             try Poppy: a WAV and its words become a lip-synced video
echo  Make Mouth Pack.bat  make a mouth pack for your own idle video
echo                       (first run Download Mouth Model.bat: about 17 GB, 12 GB graphics card or more)
echo  Engine.bat           the streaming worker for your own app (see docs\Worker_Protocol.md)
echo.
pause
exit /b 0

:fail
echo.
echo Setup stopped. Fix the problem above and run setup.bat again: it carries on where it stopped.
pause
exit /b 1
