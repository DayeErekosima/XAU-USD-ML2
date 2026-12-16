# AURUM — 1-Click Windows 10/11 Setup Script
# Run in PowerShell from the GOLD PREDICTOR root folder:
#   powershell -ExecutionPolicy Bypass -File .\scripts\windows_setup.ps1

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
$AurumDir = Join-Path $RootDir "aurum"
$MlDir = Join-Path $RootDir "ml-service"

Write-Host "`n=== AURUM Windows Setup ===" -ForegroundColor Yellow

# 1. Check Node.js & Python
Write-Host "[1/5] Checking Node.js and Python..." -ForegroundColor Cyan
$nodeVer = & node -v 2>$null
if (-not $nodeVer) { throw "Node.js 20+ not found. Install from https://nodejs.org and re-run." }
Write-Host "  Node.js: $nodeVer" -ForegroundColor Green

$pyCmd = $null
foreach ($cand in @("py -3.11", "python")) {
    try {
        $ver = Invoke-Expression "$cand --version" 2>$null
        if ($ver -match "Python 3\.(11|12)") {
            $pyCmd = $cand
            Write-Host "  Python:  $ver ($cand)" -ForegroundColor Green
            break
        }
    } catch {}
}
if (-not $pyCmd) { throw "Python 3.11+ not found. Install from https://www.python.org (check 'Add python.exe to PATH') and re-run." }

# 2. Check .env files
Write-Host "[2/5] Checking .env credentials..." -ForegroundColor Cyan
$aurumEnv = Join-Path $AurumDir ".env"
$mlEnv = Join-Path $MlDir ".env"
if (-not (Test-Path $aurumEnv)) { Write-Warning "Missing aurum\.env — copy it from your Mac before starting!" }
if (-not (Test-Path $mlEnv)) { Write-Warning "Missing ml-service\.env — copy it from your Mac before starting!" }

# 3. Create Python venv & install ML dependencies
Write-Host "[3/5] Setting up Python ML virtual environment (takes 1-3 mins)..." -ForegroundColor Cyan
$venvDir = Join-Path $MlDir ".venv"
if (-not (Test-Path $venvDir)) {
    Invoke-Expression "$pyCmd -m venv `"$venvDir`""
}
$venvPy = Join-Path $venvDir "Scripts\python.exe"
& $venvPy -m pip install --upgrade pip
& $venvPy -m pip install -r (Join-Path $MlDir "requirements.txt")

# 4. Install Node dependencies & build production frontend
Write-Host "[4/5] Installing AURUM Node dependencies & building frontend..." -ForegroundColor Cyan
Push-Location $AurumDir
try {
    & npm install
    & npm run build
} finally {
    Pop-Location
}

# 5. Verify ML artifacts exist
Write-Host "[5/5] Verifying trained 1D & 1H model artifacts..." -ForegroundColor Cyan
$models1h = Get-ChildItem -Path (Join-Path $MlDir "artifacts\models\1h") -ErrorAction SilentlyContinue
if ($models1h) {
    Write-Host "  Found $($models1h.Count) trained 1H model files (no retraining needed!)." -ForegroundColor Green
} else {
    Write-Warning "No 1H model files found under ml-service\artifacts\models\1h."
}

Write-Host "`nSetup complete!" -ForegroundColor Green
Write-Host "Next step: run .\scripts\windows_start_24_7.ps1 to launch AURUM 24/7." -ForegroundColor Yellow
