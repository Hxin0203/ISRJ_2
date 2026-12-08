param([switch]$Wave2A)
$ErrorActionPreference = 'Stop'
$revRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
if ($env:COMPUTERNAME -ne 'DESKTOP-RHKS2SI' -or $revRoot -notlike 'G:\*') {
    throw 'This queue is bound to DESKTOP-RHKS2SI and G:.'
}
$revOutput = Join-Path $revRoot 'outputs/rev_supp_local_20261207'
$revPause = Join-Path $revOutput 'wave2a/USER_PAUSE.json'
if (Test-Path -LiteralPath $revPause) {
    throw "Local queue paused by user. A new user instruction is required to resume: $revPause"
}
$revTemp = Join-Path $revOutput '_tmp'
New-Item -Path $revTemp -ItemType Directory -Force | Out-Null
foreach ($revVariable in @('TMP', 'TEMP', 'TMPDIR', 'TORCH_HOME', 'MPLCONFIGDIR', 'HF_HOME', 'CUDA_CACHE_PATH', 'PYTHONPYCACHEPREFIX')) {
    [Environment]::SetEnvironmentVariable($revVariable, $revTemp, 'Process')
}
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:CUDA_VISIBLE_DEVICES = 'GPU-d23ab9c1-073a-1ae7-92a6-7690b8f578d3'
$env:PYTHONPATH = $revRoot
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$revAuthorization = Get-Content -LiteralPath (Join-Path $revRoot 'handoff/codex_taes_tsp_20261207/USER_OVERRIDE_LOCAL_EXEC_20261207.json') -Raw | ConvertFrom-Json
$revPython = $revAuthorization.execution_host.python_executable
$revWatchdog = Join-Path $PSScriptRoot 'watchdog_check.py'
if ($Wave2A) {
    & $revPython -B (Join-Path $PSScriptRoot 'local_queue_controller.py') --register-wave2a
    if ($LASTEXITCODE -ne 0) { throw 'Wave 2A registration failed' }
}
$revExisting = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object {
    $_.CommandLine -and $_.CommandLine.Contains($revWatchdog) -and $_.CommandLine.Contains('--loop')
}
if ($revExisting) {
    $revExisting | Select-Object ProcessId, Name
    return
}
Start-Process -FilePath $revPython -ArgumentList @('-B', ('"' + $revWatchdog + '"'), '--loop') `
    -WorkingDirectory $revRoot -RedirectStandardOutput (Join-Path $revOutput 'watchdog.stdout.log') `
    -RedirectStandardError (Join-Path $revOutput 'watchdog.stderr.log') -WindowStyle Hidden -PassThru |
    Select-Object Id, ProcessName
