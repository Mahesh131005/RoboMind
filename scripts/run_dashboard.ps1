param(
    [int]$Port = 8501,
    [switch]$Headless
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$RunnerScript = Join-Path $ProjectRoot "scripts\run_dashboard.py"

if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment Python not found at $PythonExe"
}

$ArgsList = @($RunnerScript, "--port", "$Port")
if ($Headless) {
    $ArgsList += "--headless"
}

& $PythonExe @ArgsList
