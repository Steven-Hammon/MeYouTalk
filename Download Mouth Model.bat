@echo off
rem Downloads the mouth-shape model that makes new mouth packs: Fast (about 17 GB), or "Download Mouth Model.bat best"
rem (about 33 GB). Safe to close and run again: it resumes.
title MeYouTalk - downloading the mouth-shape model
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo Run setup.bat first. & pause & exit /b 1)
set "BEST="
if /i "%~1"=="best" set "BEST=--best"
echo This downloads the mouth-shape model from Hugging Face: Qwen/Qwen-Image-2.1 (its text encoder and decoder,
echo or the whole model with "best"), unsloth/Qwen-Image-2.1-Turbo-GGUF and unsloth/Qwen-Image-2.1-FP8.
echo Making a pack also uses the face-alignment detector, which downloads its own small models the first time.
echo These are third-party models with their own licences: read them on their developers' pages, and only
echo continue if you agree to them. You are responsible for following them.
echo.
choice /c 12 /n /m "  1 = I have read and agree: download   2 = stop: "
if errorlevel 2 exit /b 1
".venv\Scripts\python.exe" -u image_creator\download_models.py %BEST%
echo.
if errorlevel 1 (echo The download stopped with an error. Run this again to resume.) else (echo Finished.)
pause
