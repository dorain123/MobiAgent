param(
    [string]$PythonExe = "python",
    [string]$OutputBase = "",
    [int]$Depth = 6,
    [int]$Breadth = 8,
    [int]$CollectNumber = 100,
    [int]$Repeats = 2,
    [string]$Device = "Android"
)

$ErrorActionPreference = "Stop"
chcp 65001 > $null

$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..\..")).Path
Set-Location -LiteralPath $RepoRoot
if (-not $OutputBase) { $OutputBase = Join-Path $RepoRoot "auto_explore\results\comparison" }

$env:PYTHONPATH = "$RepoRoot\auto_explore\src;$RepoRoot" + $(if ($env:PYTHONPATH) { ";$env:PYTHONPATH" } else { "" })
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

if (-not $env:OPENROUTER_API_KEY -and $env:EXPLORER_API_KEY) {
    $env:OPENROUTER_API_KEY = $env:EXPLORER_API_KEY
}
if (-not $env:AUTO_EXPLORE_EVAL_BASE_URL -and $env:EXPLORER_BASE_URL) {
    $env:AUTO_EXPLORE_EVAL_BASE_URL = $env:EXPLORER_BASE_URL
}
if (-not $env:AUTO_EXPLORE_EVAL_API_KEY -and $env:EXPLORER_API_KEY) {
    $env:AUTO_EXPLORE_EVAL_API_KEY = $env:EXPLORER_API_KEY
}
if (-not $env:AUTO_EXPLORE_EVAL_MODEL -and $env:EXPLORER_MODEL) {
    $env:AUTO_EXPLORE_EVAL_MODEL = $env:EXPLORER_MODEL
}
if (-not $env:AUTO_EXPLORE_EVAL_ENABLE_THINKING -and $env:EXPLORER_DISABLE_THINKING) {
    $env:AUTO_EXPLORE_EVAL_ENABLE_THINKING = if ($env:EXPLORER_DISABLE_THINKING -eq "on") { "off" } else { "on" }
}

$requiredEnv = @(
    "DECIDER_BASE_URL",
    "DECIDER_API_KEY",
    "DECIDER_MODEL",
    "EXPLORER_BASE_URL",
    "OPENROUTER_API_KEY",
    "EXPLORER_MODEL",
    "EXPLORER_DISABLE_THINKING",
    "AUTO_EXPLORE_EVAL_BASE_URL",
    "AUTO_EXPLORE_EVAL_API_KEY",
    "AUTO_EXPLORE_EVAL_MODEL"
)
foreach ($name in $requiredEnv) {
    if (-not [Environment]::GetEnvironmentVariable($name, "Process")) {
        throw "Missing required environment variable: $name"
    }
}

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$xiechengAppName = [string]([char]0x643A) + [string]([char]0x7A0B)
$gaodeAppName = [string]([char]0x9AD8) + [string]([char]0x5FB7) + [string]([char]0x5730) + [string]([char]0x56FE)
$apps = @(
    @{ Label = "xiecheng"; AppName = $xiechengAppName },
    @{ Label = "gaode"; AppName = $gaodeAppName }
)

foreach ($app in $apps) {
    $outputRoot = Join-Path $OutputBase "$timestamp`_$($app.Label)"
    Write-Host "[comparison-all] app=$($app.Label) output=$outputRoot"

    $arguments = @(
        "auto_explore\comparison\run_comparison.py",
        "--output-root", $outputRoot,
        "--repeats", "$Repeats",
        "--python-executable", $PythonExe,
        "--max-samples", "0",
        "--max-tokens", "8192",
        "--request-timeout", "300",
        "--enable-thinking", $env:AUTO_EXPLORE_EVAL_ENABLE_THINKING,
        "--continue-on-error", "on",
        "--",
        "--app_name", $app.AppName,
        "--depth", "$Depth",
        "--breadth", "$Breadth",
        "--collect_number", "$CollectNumber",
        "--device", $Device,
        "--decider_base_url", $env:DECIDER_BASE_URL,
        "--decider_model", $env:DECIDER_MODEL,
        "--openrouter_base_url", $env:EXPLORER_BASE_URL,
        "--explorer_model", $env:EXPLORER_MODEL,
        "--explorer_disable_thinking", $env:EXPLORER_DISABLE_THINKING,
        "--enable_sensitive_action_guard", "on",
        "--use_qwen3", "on",
        "--allow_hierarchy_text_decider", "on"
    )

    & $PythonExe @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Comparison run failed for $($app.Label) with exit code $LASTEXITCODE"
    }
}

Write-Host "[comparison-all] all done"
