$ErrorActionPreference='Stop'
$root='D:/code/Xin/ISRJ_222'
if($env:COMPUTERNAME -ne 'DESKTOP-RFFERM3'){throw 'Submission queue requires server B'}
$existing=Get-CimInstance Win32_Process | Where-Object {$_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -like '*-m tools.submission_critical_pipeline*'}
if($existing){$existing | Select-Object ProcessId,CommandLine | ConvertTo-Json;exit 0}
$out=Join-Path $root 'outputs/submission_critical_20261128'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$python=Join-Path $root '.venv/Scripts/python.exe'
$created=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine="powershell.exe -NoProfile -WindowStyle Hidden -Command `"Set-Location '$root'; & '$python' -u -m tools.submission_critical_pipeline 1>> '$out/controller.stdout.log' 2>> '$out/controller.stderr.log'`""
    CurrentDirectory=$root
}
if($created.ReturnValue -ne 0){throw 'Submission queue process creation failed'}
[ordered]@{pid=$created.ProcessId;launched_utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $out 'LAUNCH_RECEIPT.json')
Get-Content (Join-Path $out 'LAUNCH_RECEIPT.json') -Raw
