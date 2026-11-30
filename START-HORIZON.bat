@echo off
REM Project Horizon launcher (forwards into WSL2 on Windows when available, or local Python 3.10+)
cd /d "%~dp0"
where wsl >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    echo Forwarding to WSL2 Linux environment ^(recommended for io_uring O_DIRECT NVMe streaming^)...
    wsl bash ./horizon.sh %*
    exit /b %ERRORLEVEL%
)
python -u horizon.py %*
