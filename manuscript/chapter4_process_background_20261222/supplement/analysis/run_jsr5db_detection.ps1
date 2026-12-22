$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$workspace = 'D:/code/Xin/ISRJ_222/outputs/rev_supp_server_20261208/workspace'
$temp = Join-Path $workspace 'outputs/rev_supp_local_20261207/_tmp'
$run = (Resolve-Path -LiteralPath $PSScriptRoot).Path
if ($env:COMPUTERNAME -ne 'DESKTOP-RFFERM3' -or
    -not $run.StartsWith((Resolve-Path -LiteralPath $temp).Path + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Use the registered experiment directory on server B.'
}

$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
foreach ($name in @('TMP','TEMP','TMPDIR','TORCH_HOME','CUDA_CACHE_PATH','MPLCONFIGDIR','HF_HOME','PYTHONPYCACHEPREFIX')) {
    [Environment]::SetEnvironmentVariable($name, $run, 'Process')
}
$python = 'D:/code/Xin/ISRJ_222/.venv/Scripts/python.exe'
$process = Start-Process -FilePath $python -WorkingDirectory $workspace -WindowStyle Hidden -PassThru -Wait `
    -ArgumentList @('-B','-u',"`"$run\evaluate_jsr5db_detection.py`"","`"$run`"") `
    -RedirectStandardOutput (Join-Path $run 'run.stdout.log') `
    -RedirectStandardError (Join-Path $run 'run.stderr.log')
exit $process.ExitCode
