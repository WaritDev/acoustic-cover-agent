# Register or remove the zero-token Windows Task Scheduler job for Acoustic Cover Drive Watcher.
# Runs `drive_watcher.py --once` silently every N minutes (no Antigravity IDE needed!).
#
# Usage:
#   # Install (every 10 minutes, hidden background window)
#   powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows_scheduler.ps1 -IntervalMinutes 10
#
#   # Uninstall
#   powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows_scheduler.ps1 -Remove

param(
    [int]$IntervalMinutes = 10,
    [string]$TaskName = "AcousticCoverDriveWatcher",
    [switch]$Remove
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path "$PSScriptRoot\..").Path
$PythonW = Join-Path $RepoRoot ".venv\Scripts\pythonw.exe"
$PythonExe = if (Test-Path $PythonW) { $PythonW } else { Join-Path $RepoRoot ".venv\Scripts\python.exe" }
$ScriptPath = Join-Path $RepoRoot "drive_watcher.py"
$ConfigPath = Join-Path $RepoRoot "config.yaml"

if ($Remove) {
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "[OK] Removed scheduled task '$TaskName'."
    } else {
        Write-Host "[INFO] Scheduled task '$TaskName' does not exist."
    }
    exit 0
}

if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment Python not found: $PythonExe"
}
if (-not (Test-Path $ScriptPath)) {
    throw "Watcher script not found: $ScriptPath"
}

$Arguments = "`"$ScriptPath`" --config `"$ConfigPath`" --once"
$Action = New-ScheduledTaskAction -Execute $PythonExe -Argument $Arguments -WorkingDirectory $RepoRoot
$Trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes $IntervalMinutes) `
    -RepetitionDuration (New-TimeSpan -Days 3650)
$Settings = New-ScheduledTaskSettingsSet `
    -MultipleInstances IgnoreNew `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 45)
$Principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Principal $Principal `
    -Description "Zero-token background watcher that renders ready mov+txt acoustic cover pairs from locally synced Google Drive into Rendered/ (MP4 only)." `
    -Force | Out-Null

Write-Host "[OK] Registered Windows Task Scheduler job '$TaskName' (every $IntervalMinutes min)."
Write-Host "     Python: $PythonExe"
Write-Host "     Script: $ScriptPath"
Write-Host "     Note: Make sure 'google_drive.local_sync_dir' is set in config.yaml before waiting for runs."
Write-Host "     Run now test: Start-ScheduledTask -TaskName '$TaskName'"
