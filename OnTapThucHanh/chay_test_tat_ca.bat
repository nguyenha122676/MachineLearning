@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
set PYTHONIOENCODING=utf-8

set "PY=%~dp0..\FinalProject\work\.venv\Scripts\python.exe"
if not exist "%PY%" (
    where python >nul 2>nul
    if not errorlevel 1 (
        set "PY=python"
    ) else (
        set "PY=py"
    )
)

"%PY%" "%~dp0_run_all_tests.py" %*
set "EXIT_CODE=%errorlevel%"

if not defined NO_PAUSE (
    set "CMDLINE=!cmdcmdline!"
    echo !CMDLINE! | find /i "/c" >nul
    if not errorlevel 1 pause
)
exit /b %EXIT_CODE%
