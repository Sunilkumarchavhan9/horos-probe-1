<#
.SYNOPSIS
    HOROS PROBE-1 Phase 1 / 1.1 / 1.2 offline validation script.
.DESCRIPTION
    Verifies Python 3.12, creates a project-local .venv if absent, installs exact
    pinned offline dependencies from reproducibility/requirements-freeze.txt,
    runs focused and full Research-003 pytest suites, and executes calibration
    --check-only. Never launches Modal, Isaac Sim, GPU jobs, or training.
#>
[CmdletBinding()]
param(
    [switch]$SkipInstall,
    [string]$ExperimentsDir = "Research-003/experiments"
)

$ErrorActionPreference = "Continue"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $RepoRoot

Write-Host "=== HOROS PROBE-1 Phase 1 Offline Validation ===" -ForegroundColor Cyan
Write-Host "RepoRoot: $RepoRoot"

# 1. Verify Python 3.12 interpreter (do not install automatically)
$PyExe = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    $v = & py -3.12 --version 2>&1
    if ($LASTEXITCODE -eq 0 -and "$v" -match "Python 3\.12") {
        $PyExe = "py"
        $PyPrefix = @("-3.12")
    }
}
if (-not $PyExe -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $v = & python --version 2>&1
    if ($LASTEXITCODE -eq 0 -and "$v" -match "Python 3\.12") {
        $PyExe = "python"
        $PyPrefix = @()
    }
}
if (-not $PyExe) {
    Write-Host "[BLOCKED] Python 3.12 not found. Install manually with owner authorization:" -ForegroundColor Yellow
    Write-Host "  winget install --id Python.Python.3.12 -e"
    exit 3
}

# 2. Create project-local .venv if absent
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating project-local .venv..."
    & $PyExe @PyPrefix -m venv (Join-Path $RepoRoot ".venv")
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPython)) {
        Write-Host "[FAILED] Could not create .venv" -ForegroundColor Red
        exit 1
    }
}

# 3. Install exact pinned offline dependencies
if (-not $SkipInstall) {
    Write-Host "Installing pinned offline dependencies..."
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install numpy==1.26.4 scipy==1.14.1 h5py==3.12.1 pytest==8.3.3
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAILED] Dependency installation failed (exit $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

$env:PYTHONPATH = "Research-003/src"
$Results = @()

function Invoke-Step {
    param([string]$Label, [string[]]$StepArgs, [int[]]$BlockedExitCodes = @())
    Write-Host "`n--- $Label ---" -ForegroundColor Cyan
    & $VenvPython @StepArgs
    $code = $LASTEXITCODE
    $status = if ($code -eq 0) { "PASSED" } elseif ($BlockedExitCodes -contains $code) { "BLOCKED" } else { "FAILED" }
    Write-Host "[$status] $Label (exit=$code)" -ForegroundColor $(if ($status -eq "PASSED") { "Green" } elseif ($status -eq "BLOCKED") { "Yellow" } else { "Red" })
    $script:Results += [pscustomobject]@{ Step = $Label; Status = $status; ExitCode = $code }
}

# 4. Focused & full offline pytest suites
Invoke-Step "Rigid-body dynamics tests" @("-m", "pytest", "Research-003/tests/test_franka_rigid_body_dynamics.py", "-v")
Invoke-Step "Coupled plant & telemetry tests" @("-m", "pytest", "Research-003/tests/test_coupled_plant_and_telemetry.py", "-v")
Invoke-Step "Full Research-003 test suite" @("-m", "pytest", "Research-003/tests", "-v")

# 5. Calibration artifact readiness check (exit 2 = BLOCKED when real Smoke files absent)
Invoke-Step "Calibration --check-only" @(
    "Research-003/scripts/calibrate_coupled_franka_plant.py",
    "--experiments-dir", $ExperimentsDir,
    "--check-only"
) -BlockedExitCodes @(2)

Write-Host "`n=== SUMMARY ===" -ForegroundColor Cyan
$Results | Format-Table -AutoSize

$AnyFailed = @($Results | Where-Object { $_.Status -eq "FAILED" }).Count -gt 0
if ($AnyFailed) { exit 1 }
exit 0
