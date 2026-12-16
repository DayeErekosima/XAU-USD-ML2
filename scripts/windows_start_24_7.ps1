# AURUM — 24/7 Windows Watchdog Launcher (Production Mode)
# Keeps both ml-service (:8001) and AURUM Gateway (:3000) running 24/7 with auto-restart on crash.
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\scripts\windows_start_24_7.ps1

$ErrorActionPreference = "Continue"
$RootDir = Split-Path -Parent $PSScriptRoot
$AurumDir = Join-Path $RootDir "aurum"
$MlDir = Join-Path $RootDir "ml-service"
$LogDir = Join-Path $RootDir "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$VenvUvicorn = Join-Path $MlDir ".venv\Scripts\uvicorn.exe"
if (-not (Test-Path $VenvUvicorn)) {
    Write-Error "ml-service\.venv not found. Run .\scripts\windows_setup.ps1 first."
    exit 1
}

$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:PORT = "3000"
$env:NODE_ENV = "production"

Write-Host "=== Starting AURUM 24/7 Services ===" -ForegroundColor Yellow
Write-Host "  Dashboard URL: http://localhost:3000" -ForegroundColor Green
Write-Host "  Logs folder:   $LogDir" -ForegroundColor Cyan
Write-Host "  Press Ctrl+C to stop both services.`n" -ForegroundColor Gray

# Start ML Service watchdog job
$mlJob = Start-Job -ScriptBlock {
    param($mlDir, $uvicornExe, $logDir)
    $env:OMP_NUM_THREADS = "1"
    $env:MKL_NUM_THREADS = "1"
    while ($true) {
        $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        Add-Content -Path (Join-Path $logDir "ml-service.log") -Value "[$ts] Starting ml-service on 127.0.0.1:8001..."
        & $uvicornExe app.main:app --app-dir $mlDir --host 127.0.0.1 --port 8001 *>> (Join-Path $logDir "ml-service.log")
        $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        Add-Content -Path (Join-Path $logDir "ml-service.log") -Value "[$ts2] ml-service exited. Restarting in 5s..."
        Start-Sleep -Seconds 5
    }
} -ArgumentList $MlDir, $VenvUvicorn, $LogDir

Start-Sleep -Seconds 4

# Start AURUM Gateway watchdog job
$gwJob = Start-Job -ScriptBlock {
    param($aurumDir, $logDir)
    Set-Location $aurumDir
    $env:PORT = "3000"
    $env:NODE_ENV = "production"
    while ($true) {
        $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        Add-Content -Path (Join-Path $logDir "aurum-gateway.log") -Value "[$ts] Starting AURUM Gateway on port 3000..."
        & npx tsx server/index.ts *>> (Join-Path $logDir "aurum-gateway.log")
        $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        Add-Content -Path (Join-Path $logDir "aurum-gateway.log") -Value "[$ts2] AURUM Gateway exited. Restarting in 5s..."
        Start-Sleep -Seconds 5
    }
} -ArgumentList $AurumDir, $LogDir

try {
    while ($true) {
        Start-Sleep -Seconds 15
    }
} finally {
    Write-Host "`nStopping AURUM 24/7 services..." -ForegroundColor Yellow
    Stop-Job $mlJob, $gwJob -ErrorAction SilentlyContinue
    Remove-Job $mlJob, $gwJob -Force -ErrorAction SilentlyContinue
}
