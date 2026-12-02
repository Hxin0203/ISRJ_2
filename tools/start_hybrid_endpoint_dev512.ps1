$ErrorActionPreference = 'Stop'
$root = 'D:/code/Xin/ISRJ_222'
if ($env:COMPUTERNAME -ne 'DESKTOP-RFFERM3') { throw 'Server B only' }
$state = Join-Path $root 'outputs/hybrid_endpoint_dev512_20261202'
New-Item -ItemType Directory -Force $state | Out-Null
$existing = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match '-m tools.run_hybrid_endpoint_dev512( |$)'
}
if ($existing) { $existing | Select-Object ProcessId,CommandLine | ConvertTo-Json; exit 0 }
$created = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = "powershell.exe -NoProfile -WindowStyle Hidden -Command `"Set-Location '$root'; & '$root/.venv/Scripts/python.exe' -u -m tools.run_hybrid_endpoint_dev512 1>> '$state/controller.stdout.log' 2>> '$state/controller.stderr.log'`""
    CurrentDirectory = $root
}
if ($created.ReturnValue -ne 0) { throw 'Endpoint evaluation controller launch failed' }
[ordered]@{ pid=$created.ProcessId; started_utc=[DateTime]::UtcNow.ToString('o'); module='tools.run_hybrid_endpoint_dev512' } |
    ConvertTo-Json | Set-Content "$state/LAUNCH.json" -Encoding UTF8
Get-Content "$state/LAUNCH.json" -Raw
