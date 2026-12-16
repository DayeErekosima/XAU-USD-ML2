# Optional: Registers a Windows Task Scheduler job so AURUM starts automatically on Windows boot.
# Run PowerShell as Administrator:
#   powershell -ExecutionPolicy Bypass -File .\scripts\windows_create_autostart_task.ps1

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
$StartScript = Join-Path $RootDir "scripts\windows_start_24_7.ps1"

$Action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$StartScript`""
$Trigger = New-ScheduledTaskTrigger -AtStartup
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit (New-TimeSpan -Days 3650)

Register-ScheduledTask -TaskName "AURUM_Gold_24_7" -Action $Action -Trigger $Trigger -Settings $Settings -RunLevel Highest -Force
Write-Host "Registered Windows startup task 'AURUM_Gold_24_7'." -ForegroundColor Green
Write-Host "Tip: Add AUTO_TRADE_ON_BOOT=true to aurum\.env if you want Practice Demo Auto-Trade to arm automatically after a Windows reboot." -ForegroundColor Yellow
