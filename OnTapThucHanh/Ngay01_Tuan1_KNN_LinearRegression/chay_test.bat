@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
set PYTHONIOENCODING=utf-8

set "PY=%~dp0..\..\FinalProject\work\.venv\Scripts\python.exe"
if not exist "%PY%" (
    where python >nul 2>nul
    if not errorlevel 1 (
        set "PY=python"
    ) else (
        set "PY=py"
    )
)

set "TARGET=%~dp0bai_tap_thuc_hanh.py"
if /i "%~1"=="dap_an" set "TARGET=%~dp0dap_an_tham_khao.py"

"%PY%" "%TARGET%"
set "EXIT_CODE=%errorlevel%"

if not defined NO_PAUSE (
    set "CMDLINE=!cmdcmdline!"
    echo !CMDLINE! | find /i "/c" >nul
    if not errorlevel 1 pause
)
exit /b %EXIT_CODE%
