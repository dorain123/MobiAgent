@echo off
chcp 65001 >nul
call "%~dp0run_ablation.bat" %*
exit /b %ERRORLEVEL%
