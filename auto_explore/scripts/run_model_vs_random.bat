@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

rem Run AutoSearch vs random baselines: autosearch, random_sequence, random_dfs.
rem Privacy note: pass API keys through environment variables.

set "APP_NAME=Netease"
set "DEPTH=3"
set "BREADTH=5"
set "COLLECT_NUMBER=100"
set "REPEATS=3"
set "DEVICE=Android"
set "OUTPUT_ROOT="
set "METHOD_ARGS="

if defined AUTO_EXPLORE_APP_NAME set "APP_NAME=%AUTO_EXPLORE_APP_NAME%"
if defined AUTO_EXPLORE_DEPTH set "DEPTH=%AUTO_EXPLORE_DEPTH%"
if defined AUTO_EXPLORE_BREADTH set "BREADTH=%AUTO_EXPLORE_BREADTH%"
if defined AUTO_EXPLORE_COLLECT_NUMBER set "COLLECT_NUMBER=%AUTO_EXPLORE_COLLECT_NUMBER%"
if defined AUTO_EXPLORE_MODEL_RANDOM_REPEATS set "REPEATS=%AUTO_EXPLORE_MODEL_RANDOM_REPEATS%"
if defined AUTO_EXPLORE_DEVICE set "DEVICE=%AUTO_EXPLORE_DEVICE%"
if defined AUTO_EXPLORE_MODEL_RANDOM_OUTPUT_ROOT set "OUTPUT_ROOT=%AUTO_EXPLORE_MODEL_RANDOM_OUTPUT_ROOT%"
if defined AUTO_EXPLORE_MODEL_RANDOM_METHOD set "METHOD_ARGS=--method %AUTO_EXPLORE_MODEL_RANDOM_METHOD%"

if not defined DECIDER_BASE_URL set "DECIDER_BASE_URL="
if defined AUTO_EXPLORE_DECIDER_BASE_URL set "DECIDER_BASE_URL=%AUTO_EXPLORE_DECIDER_BASE_URL%"
if not defined DECIDER_MODEL set "DECIDER_MODEL=MobiMind-1.5-4B"
if defined AUTO_EXPLORE_DECIDER_MODEL set "DECIDER_MODEL=%AUTO_EXPLORE_DECIDER_MODEL%"

if not defined EXPLORER_MODEL set "EXPLORER_MODEL=Qwen3.6-35B-A3B"
if defined AUTO_EXPLORE_EXPLORER_MODEL set "EXPLORER_MODEL=%AUTO_EXPLORE_EXPLORER_MODEL%"
if not defined OPENROUTER_BASE_URL set "OPENROUTER_BASE_URL="
if defined AUTO_EXPLORE_EXPLORER_BASE_URL set "OPENROUTER_BASE_URL=%AUTO_EXPLORE_EXPLORER_BASE_URL%"
if defined EXPLORER_BASE_URL set "OPENROUTER_BASE_URL=%EXPLORER_BASE_URL%"
if defined EXPLORER_API_KEY set "OPENROUTER_API_KEY=%EXPLORER_API_KEY%"
if defined AUTO_EXPLORE_EXPLORER_API_KEY set "OPENROUTER_API_KEY=%AUTO_EXPLORE_EXPLORER_API_KEY%"
if not defined EXPLORER_DISABLE_THINKING set "EXPLORER_DISABLE_THINKING=on"

if not defined AUTO_EXPLORE_EVAL_MODEL set "AUTO_EXPLORE_EVAL_MODEL=%EXPLORER_MODEL%"
if not defined AUTO_EXPLORE_EVAL_BASE_URL set "AUTO_EXPLORE_EVAL_BASE_URL=%OPENROUTER_BASE_URL%"
if not defined AUTO_EXPLORE_EVAL_API_KEY set "AUTO_EXPLORE_EVAL_API_KEY=%OPENROUTER_API_KEY%"

if "%OPENROUTER_BASE_URL%"=="" (
    echo Error: Please set AUTO_EXPLORE_EXPLORER_BASE_URL or EXPLORER_BASE_URL before running.
    pause
    exit /b 1
)

if "%OPENROUTER_API_KEY%"=="" (
    echo Error: Please set OPENROUTER_API_KEY, EXPLORER_API_KEY, or AUTO_EXPLORE_EXPLORER_API_KEY.
    pause
    exit /b 1
)

if "%AUTO_EXPLORE_EVAL_MODEL%"=="" (
    echo Error: Please set AUTO_EXPLORE_EVAL_MODEL.
    pause
    exit /b 1
)

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "AUTO_EXPLORE_DIR=%%~fI"
for %%I in ("%AUTO_EXPLORE_DIR%\..") do set "REPO_ROOT=%%~fI"
set "SRC_ROOT=%AUTO_EXPLORE_DIR%\src"

set "PYTHON_EXE=python"
if defined AUTO_EXPLORE_PYTHON_EXE set "PYTHON_EXE=%AUTO_EXPLORE_PYTHON_EXE%"

if "%PYTHONPATH%"=="" (
    set "PYTHONPATH=%SRC_ROOT%;%REPO_ROOT%"
) else (
    set "PYTHONPATH=%SRC_ROOT%;%REPO_ROOT%;%PYTHONPATH%"
)

echo Running model-vs-random app=%APP_NAME% depth=%DEPTH% breadth=%BREADTH% collect_number=%COLLECT_NUMBER% repeats=%REPEATS%
if not "%METHOD_ARGS%"=="" echo Method filter: %METHOD_ARGS%
if not "%OUTPUT_ROOT%"=="" echo Output root: %OUTPUT_ROOT%

set CMD="%PYTHON_EXE%" auto_explore\comparison\model_vs_random.py ^
 --app_name "%APP_NAME%" ^
 --depth "%DEPTH%" ^
 --breadth "%BREADTH%" ^
 --collect_number "%COLLECT_NUMBER%" ^
 --repeats "%REPEATS%" ^
 --device "%DEVICE%" ^
 --decider_base_url "%DECIDER_BASE_URL%" ^
 --decider_api_key "%DECIDER_API_KEY%" ^
 --decider_model "%DECIDER_MODEL%" ^
 --openrouter_base_url "%OPENROUTER_BASE_URL%" ^
 --openrouter_api_key "%OPENROUTER_API_KEY%" ^
 --explorer_model "%EXPLORER_MODEL%" ^
 --explorer_disable_thinking "%EXPLORER_DISABLE_THINKING%" ^
 --judge_base_url "%AUTO_EXPLORE_EVAL_BASE_URL%" ^
 --judge_api_key "%AUTO_EXPLORE_EVAL_API_KEY%" ^
 --judge_model "%AUTO_EXPLORE_EVAL_MODEL%" ^
 %METHOD_ARGS%

if not "%OUTPUT_ROOT%"=="" set CMD=%CMD% --output-root "%OUTPUT_ROOT%"

pushd "%REPO_ROOT%"
%CMD%
set "EXIT_CODE=%ERRORLEVEL%"
popd

pause
exit /b %EXIT_CODE%
