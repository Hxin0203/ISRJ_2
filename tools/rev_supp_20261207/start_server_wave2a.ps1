param([switch]$RunWatchdog, [switch]$RunController)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$project = 'D:/code/Xin/ISRJ_222'
$expected = [IO.Path]::GetFullPath("$project/outputs/rev_supp_server_20261208/workspace")
if ($env:COMPUTERNAME -ne 'DESKTOP-RFFERM3' -or $root -ne $expected) {
    throw 'Wave 2A requires its registered isolated workspace on server B.'
}
$out = Join-Path $root 'outputs/rev_supp_local_20261207'
if (Test-Path -LiteralPath (Join-Path $out 'wave2a/USER_PAUSE.json')) {
    throw 'Server Wave 2A is paused.'
}
$temp = Join-Path $out '_tmp'
New-Item -Path $temp -ItemType Directory -Force | Out-Null
foreach ($name in @('TMP','TEMP','TMPDIR','TORCH_HOME','MPLCONFIGDIR','HF_HOME','CUDA_CACHE_PATH','PYTHONPYCACHEPREFIX')) {
    [Environment]::SetEnvironmentVariable($name, $temp, 'Process')
}
$env:PYTHONPATH = $root
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
[Environment]::SetEnvironmentVariable('CUDA_VISIBLE_DEVICES', $null, 'Process')
$python = Join-Path $project '.venv/Scripts/python.exe'
$watchdog = Join-Path $PSScriptRoot 'watchdog_check.py'
if ($RunController) {
    & $python -B (Join-Path $PSScriptRoot 'local_queue_controller.py') --wave2a 1>> (Join-Path $out 'wave2a/controller.log') 2>&1
    exit $LASTEXITCODE
}
if ($RunWatchdog) {
    & $python -B $watchdog --loop 1>> (Join-Path $out 'watchdog.stdout.log') 2>> (Join-Path $out 'watchdog.stderr.log')
    exit $LASTEXITCODE
}
& $python -B (Join-Path $PSScriptRoot 'wave2a_server.py')
if ($LASTEXITCODE -ne 0) { throw 'Server Wave 2A preflight failed.' }
$existing = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
    $_.CommandLine -and $_.CommandLine.Contains($watchdog) -and $_.CommandLine.Contains('--loop')
}
if ($existing) {
    $existing | Select-Object ProcessId, Name
    return
}
$taskName = 'ISRJ_222 Wave 2A server watchdog'
$principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
    -LogonType S4U -RunLevel Highest
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -WorkingDirectory $root `
    -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$PSCommandPath`" -RunWatchdog"
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
$task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if ($task -and $task.Actions.Arguments -ne $action.Arguments) {
    throw 'An existing scheduled task has a different Wave 2A entry point.'
}
if (!$task) {
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal `
        -Trigger (New-ScheduledTaskTrigger -AtStartup) -Settings $settings | Out-Null
}
Start-ScheduledTask -TaskName $taskName
Get-ScheduledTask -TaskName $taskName | Select-Object TaskName, State
