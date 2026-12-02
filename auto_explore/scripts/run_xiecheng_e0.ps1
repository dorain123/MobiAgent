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
if (-not $OutputBase) { $OutputBase = Join-Path $RepoRoot "auto_explore\results\ablation" }

$env:PYTHONPATH = "$RepoRoot\auto_explore\src;$RepoRoot" + $(if ($env:PYTHONPATH) { ";$env:PYTHONPATH" } else { "" })
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

if (-not $env:DECIDER_MODEL) { $env:DECIDER_MODEL = "MobiMind-1.5-4B" }
if (-not $env:DECIDER_API_KEY) { $env:DECIDER_API_KEY = "EMPTY" }
if (-not $env:EXPLORER_MODEL) { $env:EXPLORER_MODEL = "Qwen3.5-35B-A3B" }
if (-not $env:EXPLORER_DISABLE_THINKING) { $env:EXPLORER_DISABLE_THINKING = "on" }
if (-not $env:OPENROUTER_API_KEY -and $env:EXPLORER_API_KEY) {
    $env:OPENROUTER_API_KEY = $env:EXPLORER_API_KEY
}
foreach ($name in @("DECIDER_BASE_URL", "EXPLORER_BASE_URL", "OPENROUTER_API_KEY")) {
    if (-not [Environment]::GetEnvironmentVariable($name, "Process")) {
        throw "Missing required environment variable: $name"
    }
}

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$xiechengAppName = [string]([char]0x643A) + [string]([char]0x7A0B)
$outputRoot = Join-Path $OutputBase "$timestamp`_xiecheng_E0"

Write-Host "[xiecheng-e0] output=$outputRoot"

$arguments = @(
    "-m", "auto_explore.cli.ablation_runner",
    "--output-root", $outputRoot,
    "--repeats", "$Repeats",
    "--python-executable", $PythonExe,
    "--experiment", "E0_full",
    "--",
    "--app_name", $xiechengAppName,
    "--depth", "$Depth",
    "--breadth", "$Breadth",
    "--collect_number", "$CollectNumber",
    "--device", $Device,
    "--decider_base_url", $env:DECIDER_BASE_URL,
    "--decider_api_key", $env:DECIDER_API_KEY,
    "--decider_model", $env:DECIDER_MODEL,
    "--openrouter_base_url", $env:EXPLORER_BASE_URL,
    "--openrouter_api_key", $env:OPENROUTER_API_KEY,
    "--explorer_model", $env:EXPLORER_MODEL,
    "--explorer_disable_thinking", $env:EXPLORER_DISABLE_THINKING,
    "--enable_sensitive_action_guard", "on",
    "--use_qwen3", "on",
    "--allow_hierarchy_text_decider", "on"
)

& $PythonExe @arguments
if ($LASTEXITCODE -ne 0) {
    throw "Xiecheng E0 run failed with exit code $LASTEXITCODE"
}

Write-Host "[xiecheng-e0] done"
