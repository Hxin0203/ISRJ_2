$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'start_local_queue.ps1') | Out-Null
$reviewRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$reviewFile = Join-Path $PSScriptRoot 'two_hour_audit.py'
$reviewOutput = Join-Path $reviewRoot 'outputs/rev_supp_local_20261207'
$reviewExisting = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object {
    $_.CommandLine -and $_.CommandLine.Contains($reviewFile) -and $_.CommandLine.Contains('--loop')
}
if ($reviewExisting) {
    $reviewExisting | Select-Object ProcessId, Name
    return
}
$reviewOverride = Get-Content -LiteralPath (Join-Path $reviewRoot 'handoff/codex_taes_tsp_20261207/USER_OVERRIDE_LOCAL_EXEC_20261207.json') -Raw | ConvertFrom-Json
Start-Process -FilePath $reviewOverride.execution_host.python_executable `
    -ArgumentList @('-B', ('"' + $reviewFile + '"'), '--loop') -WorkingDirectory $reviewRoot `
    -RedirectStandardOutput (Join-Path $reviewOutput 'two_hour_audit.stdout.log') `
    -RedirectStandardError (Join-Path $reviewOutput 'two_hour_audit.stderr.log') -WindowStyle Hidden -PassThru |
    Select-Object Id, ProcessName
