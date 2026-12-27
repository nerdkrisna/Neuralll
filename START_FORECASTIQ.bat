@echo off
title ForecastIQ - One-Click Showcase Launcher
color 0B
set "SCRIPT_DIR=%~dp0"
set "PS_SCRIPT=%SCRIPT_DIR%scripts\launch_forecastiq.ps1"

if not exist "%PS_SCRIPT%" (
    echo [ERROR] Could not find launcher script: "%PS_SCRIPT%"
    echo Make sure you did not move START_FORECASTIQ.bat away from the scripts folder.
    pause
    exit /b 1
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%PS_SCRIPT%"
if errorlevel 1 (
    echo.
    echo [INFO] Launcher exited with code %errorlevel%.
    pause
)
