@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

rem Auto Explore comparison runner for Windows.
rem Default output:
rem   auto_explore\results\comparison\yyyyMMdd_HHmmss_<app_name>\
rem
rem Privacy note:
rem   Do not write API keys or private service URLs into this file.
rem   Pass them from environment variables instead, for example:
rem     set DECIDER_BASE_URL=
rem     set DECIDER_API_KEY=your-decider-key
rem     set DECIDER_MODEL=MobiMind-1.5-4B
rem     set EXPLORER_BASE_URL=
rem     set EXPLORER_API_KEY=your-explorer-key
rem     set EXPLORER_MODEL=Qwen3.5-35B-A3B
rem     set EXPLORER_DISABLE_THINKING=on
rem     set AUTO_EXPLORE_EVAL_API_KEY=your-judge-key
rem     set AUTO_EXPLORE_EVAL_MODEL=Qwen3.5-35B-A3B
rem
rem Optional first argument:
rem   run_ablation_experiment.bat 50
rem means each experiment run collects at most 50 complete paths and evaluates
rem at most 50 samples.
rem
rem Optional experiment selection:
rem   run_ablation_experiment.bat E0_full 50
rem runs and evaluates only E0_full with the same sample limit.

set "APP_NAME=淘宝"
set "DEPTH=6"
set "BREADTH=8"
set "DEVICE=Android"
set "REPEATS=2"
set "SELECTED_EXPERIMENT=E8_no_async_artifact_io"
set "EXPERIMENT_ARGS="
set "SAMPLE_LIMIT=0"
set "COLLECT_NUMBER=50"
set "EVAL_MAX_SAMPLES=0"

if not "%~1"=="" (
    echo %~1| findstr /r "^[0-9][0-9]*$" >nul
    if errorlevel 1 (
        set "SELECTED_EXPERIMENT=%~1"
        if not "%~2"=="" set "SAMPLE_LIMIT=%~2"
    ) else (
        set "SAMPLE_LIMIT=%~1"
    )
)

rem Decider configuration.
if not defined DECIDER_BASE_URL set "DECIDER_BASE_URL="
if not defined DECIDER_MODEL set "DECIDER_MODEL=MobiMind-1.5-4B"
if not defined DECIDER_API_KEY set "DECIDER_API_KEY="

rem Explorer configuration.
if not defined EXPLORER_MODEL set "EXPLORER_MODEL=Qwen3.5-35B-A3B"
if not defined OPENROUTER_BASE_URL set "OPENROUTER_BASE_URL="
if not defined OPENROUTER_API_KEY set "OPENROUTER_API_KEY="
if not defined EXPLORER_DISABLE_THINKING set "EXPLORER_DISABLE_THINKING=on"
if not defined AUTO_EXPLORE_EVAL_MODEL set "AUTO_EXPLORE_EVAL_MODEL=%EXPLORER_MODEL%"
if not defined AUTO_EXPLORE_EVAL_API_KEY set "AUTO_EXPLORE_EVAL_API_KEY=%OPENROUTER_API_KEY%"
if not defined AUTO_EXPLORE_EVAL_BASE_URL set "AUTO_EXPLORE_EVAL_BASE_URL=%OPENROUTER_BASE_URL%"

rem Runtime options.
set "USE_QWEN3=on"
set "ALLOW_HIERARCHY_TEXT_DECIDER=on"
set "ENABLE_SENSITIVE_ACTION_GUARD=on"

rem BBox refinement options.
set "BBOX_IOU_THRESHOLD=0.3"
set "BBOX_CENTER_DIST_RATIO=0.08"
set "BBOX_AREA_RATIO_MIN=0.5"
set "BBOX_AREA_RATIO_MAX=2.0"

rem Popup handling.
set "POPUP_DISMISS_MAX_ATTEMPTS=2"

rem UI collection options used by the U0/U1 comparison experiments.
set "UI_COLLECT_ASYNC=on"
set "UI_COLLECT_QUEUE_SIZE=8"
set "UI_COLLECT_DRAIN_ON_EXIT=on"
set "UI_COLLECT_DRAIN_TIMEOUT_SEC=180"
set "UI_COLLECT_USE_VLM=on"
set "UI_COLLECT_VLM_TEXT_ONLY=off"
set "UI_COLLECT_VLM_MODEL=qwen/qwen3-vl-30b-a3b-instruct"
set "UI_COLLECT_BASE_URL="
set "UI_COLLECT_API_KEY="
set "UI_COLLECT_MAX_ITEMS=32"
set "UI_COLLECT_MAX_VLM_CALLS=12"
set "UI_COLLECT_MIN_AREA=16"

if defined AUTO_EXPLORE_APP_NAME set "APP_NAME=%AUTO_EXPLORE_APP_NAME%"
if defined AUTO_EXPLORE_COMPARISON_REPEATS set "REPEATS=%AUTO_EXPLORE_COMPARISON_REPEATS%"
if defined AUTO_EXPLORE_DEPTH set "DEPTH=%AUTO_EXPLORE_DEPTH%"
if defined AUTO_EXPLORE_BREADTH set "BREADTH=%AUTO_EXPLORE_BREADTH%"
if defined AUTO_EXPLORE_DEVICE set "DEVICE=%AUTO_EXPLORE_DEVICE%"
if defined AUTO_EXPLORE_EXPERIMENT set "SELECTED_EXPERIMENT=%AUTO_EXPLORE_EXPERIMENT%"
if defined AUTO_EXPLORE_SAMPLE_LIMIT set "SAMPLE_LIMIT=%AUTO_EXPLORE_SAMPLE_LIMIT%"
if defined AUTO_EXPLORE_COLLECT_NUMBER set "COLLECT_NUMBER=%AUTO_EXPLORE_COLLECT_NUMBER%"
if defined AUTO_EXPLORE_EVAL_MAX_SAMPLES set "EVAL_MAX_SAMPLES=%AUTO_EXPLORE_EVAL_MAX_SAMPLES%"
if defined AUTO_EXPLORE_DECIDER_BASE_URL set "DECIDER_BASE_URL=%AUTO_EXPLORE_DECIDER_BASE_URL%"
if defined AUTO_EXPLORE_DECIDER_MODEL set "DECIDER_MODEL=%AUTO_EXPLORE_DECIDER_MODEL%"
if defined AUTO_EXPLORE_EXPLORER_MODEL set "EXPLORER_MODEL=%AUTO_EXPLORE_EXPLORER_MODEL%"
if defined AUTO_EXPLORE_EXPLORER_BASE_URL set "OPENROUTER_BASE_URL=%AUTO_EXPLORE_EXPLORER_BASE_URL%"
if defined AUTO_EXPLORE_EXPLORER_API_KEY set "OPENROUTER_API_KEY=%AUTO_EXPLORE_EXPLORER_API_KEY%"
if defined AUTO_EXPLORE_EXPLORER_DISABLE_THINKING set "EXPLORER_DISABLE_THINKING=%AUTO_EXPLORE_EXPLORER_DISABLE_THINKING%"
if defined AUTO_EXPLORE_ENABLE_SENSITIVE_ACTION_GUARD set "ENABLE_SENSITIVE_ACTION_GUARD=%AUTO_EXPLORE_ENABLE_SENSITIVE_ACTION_GUARD%"
if defined EXPLORER_BASE_URL set "OPENROUTER_BASE_URL=%EXPLORER_BASE_URL%"
if defined EXPLORER_API_KEY set "OPENROUTER_API_KEY=%EXPLORER_API_KEY%"
if defined AUTO_EXPLORE_UI_COLLECT_BASE_URL set "UI_COLLECT_BASE_URL=%AUTO_EXPLORE_UI_COLLECT_BASE_URL%"
if defined AUTO_EXPLORE_UI_COLLECT_API_KEY set "UI_COLLECT_API_KEY=%AUTO_EXPLORE_UI_COLLECT_API_KEY%"
if defined UI_COLLECT_BASE_URL set "UI_COLLECT_BASE_URL=%UI_COLLECT_BASE_URL%"
if "%UI_COLLECT_BASE_URL%"=="" set "UI_COLLECT_BASE_URL=%OPENROUTER_BASE_URL%"
if "%UI_COLLECT_API_KEY%"=="" set "UI_COLLECT_API_KEY=%OPENROUTER_API_KEY%"

if not "%SAMPLE_LIMIT%"=="0" (
    if "%COLLECT_NUMBER%"=="0" set "COLLECT_NUMBER=%SAMPLE_LIMIT%"
    if "%EVAL_MAX_SAMPLES%"=="0" set "EVAL_MAX_SAMPLES=%SAMPLE_LIMIT%"
)

if /I "%SELECTED_EXPERIMENT%"=="all" set "SELECTED_EXPERIMENT="
if not "%SELECTED_EXPERIMENT%"=="" set EXPERIMENT_ARGS=--experiment "%SELECTED_EXPERIMENT%"

if "%OPENROUTER_BASE_URL%"=="" (
    echo Error: Please set AUTO_EXPLORE_EXPLORER_BASE_URL or EXPLORER_BASE_URL before running.
    pause
    exit /b 1
)

if "%OPENROUTER_API_KEY%"=="" (
    echo Error: Please set EXPLORER_API_KEY, OPENROUTER_API_KEY, or AUTO_EXPLORE_EXPLORER_API_KEY before running.
    pause
    exit /b 1
)

if "%AUTO_EXPLORE_EVAL_MODEL%"=="" (
    echo Error: Please set AUTO_EXPLORE_EVAL_MODEL before running comparison evaluation.
    echo Example:
    echo   set AUTO_EXPLORE_EVAL_MODEL=Qwen3.5-35B-A3B
    pause
    exit /b 1
)

if "%APP_NAME%"=="" (
    echo Error: APP_NAME is empty.
    echo Please set AUTO_EXPLORE_APP_NAME before running, for example:
    echo   set AUTO_EXPLORE_APP_NAME=小红书
    pause
    exit /b 1
)

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "AUTO_EXPLORE_DIR=%%~fI"
for %%I in ("%AUTO_EXPLORE_DIR%\..") do set "REPO_ROOT=%%~fI"
set "SRC_ROOT=%AUTO_EXPLORE_DIR%\src"
for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "$ts = Get-Date -Format 'yyyyMMdd_HHmmss'; $name = $env:APP_NAME -replace '[\\/:*?""<>| ]', '_'; Write-Output ($ts + '_' + $name)"`) do set "RUN_DIR_SUFFIX=%%I"
set "OUTPUT_ROOT=%AUTO_EXPLORE_DIR%\results\comparison\%RUN_DIR_SUFFIX%"

if defined AUTO_EXPLORE_COMPARISON_OUTPUT_ROOT set "OUTPUT_ROOT=%AUTO_EXPLORE_COMPARISON_OUTPUT_ROOT%"

set "PYTHON_EXE=python"
if defined AUTO_EXPLORE_PYTHON_EXE set "PYTHON_EXE=%AUTO_EXPLORE_PYTHON_EXE%"

if "%PYTHONPATH%"=="" (
    set "PYTHONPATH=%SRC_ROOT%"
) else (
    set "PYTHONPATH=%SRC_ROOT%;%PYTHONPATH%"
)

echo Running comparison app=%APP_NAME% depth=%DEPTH% breadth=%BREADTH% repeats=%REPEATS% ...
if "%SELECTED_EXPERIMENT%"=="" (
    echo Experiments: all comparison experiments
) else (
    echo Experiments: %SELECTED_EXPERIMENT%
)
echo Limits: collect_number=%COLLECT_NUMBER% eval_max_samples=%EVAL_MAX_SAMPLES%
echo Sensitive action guard: %ENABLE_SENSITIVE_ACTION_GUARD%
echo Decider base URL: %DECIDER_BASE_URL%
echo Output root: %OUTPUT_ROOT%

set CMD="%PYTHON_EXE%" auto_explore\comparison\run_comparison.py ^
 --repeats "%REPEATS%" ^
 --max-samples "%EVAL_MAX_SAMPLES%" ^
 --output-root "%OUTPUT_ROOT%" ^
 %EXPERIMENT_ARGS% ^
 -- ^
 --app_name "%APP_NAME%" ^
 --depth "%DEPTH%" ^
 --breadth "%BREADTH%" ^
 --device "%DEVICE%" ^
 --decider_base_url "%DECIDER_BASE_URL%" ^
 --decider_api_key "%DECIDER_API_KEY%" ^
 --decider_model "%DECIDER_MODEL%" ^
 --openrouter_base_url "%OPENROUTER_BASE_URL%" ^
 --openrouter_api_key "%OPENROUTER_API_KEY%" ^
 --explorer_model "%EXPLORER_MODEL%" ^
 --explorer_disable_thinking "%EXPLORER_DISABLE_THINKING%" ^
 --enable_sensitive_action_guard "%ENABLE_SENSITIVE_ACTION_GUARD%" ^
 --use_qwen3 "%USE_QWEN3%" ^
 --allow_hierarchy_text_decider "%ALLOW_HIERARCHY_TEXT_DECIDER%" ^
 --collect_number "%COLLECT_NUMBER%" ^
 --ui_collect_async "%UI_COLLECT_ASYNC%" ^
 --ui_collect_queue_size "%UI_COLLECT_QUEUE_SIZE%" ^
 --ui_collect_drain_on_exit "%UI_COLLECT_DRAIN_ON_EXIT%" ^
 --ui_collect_drain_timeout_sec "%UI_COLLECT_DRAIN_TIMEOUT_SEC%" ^
 --ui_collect_use_vlm "%UI_COLLECT_USE_VLM%" ^
 --ui_collect_vlm_text_only "%UI_COLLECT_VLM_TEXT_ONLY%" ^
 --ui_collect_vlm_model "%UI_COLLECT_VLM_MODEL%" ^
 --ui_collect_base_url "%UI_COLLECT_BASE_URL%" ^
 --ui_collect_api_key "%UI_COLLECT_API_KEY%" ^
 --ui_collect_max_items "%UI_COLLECT_MAX_ITEMS%" ^
 --ui_collect_max_vlm_calls "%UI_COLLECT_MAX_VLM_CALLS%" ^
 --ui_collect_min_area "%UI_COLLECT_MIN_AREA%" ^
 --bbox_iou_threshold "%BBOX_IOU_THRESHOLD%" ^
 --bbox_center_dist_ratio "%BBOX_CENTER_DIST_RATIO%" ^
 --bbox_area_ratio_min "%BBOX_AREA_RATIO_MIN%" ^
 --bbox_area_ratio_max "%BBOX_AREA_RATIO_MAX%" ^
 --popup_dismiss_max_attempts "%POPUP_DISMISS_MAX_ATTEMPTS%"

pushd "%REPO_ROOT%"
%CMD%
set "EXIT_CODE=%ERRORLEVEL%"
popd

pause
exit /b %EXIT_CODE%
