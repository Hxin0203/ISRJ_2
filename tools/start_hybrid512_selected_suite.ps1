$ErrorActionPreference = 'Stop'
$root = 'D:/code/Xin/ISRJ_222'
if ($env:COMPUTERNAME -ne 'DESKTOP-RFFERM3') { throw 'Server B only' }
$folder = Join-Path $root 'outputs/hybrid512_selected_suite_20261201'
New-Item -ItemType Directory -Force $folder | Out-Null
$existing = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match '-m tools.run_hybrid512_selected_suite( |$)'
}
if ($existing) { $existing | Select-Object ProcessId,CommandLine | ConvertTo-Json; exit 0 }
$created = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = "powershell.exe -NoProfile -WindowStyle Hidden -Command `"Set-Location '$root'; & '$root/.venv/Scripts/python.exe' -u -m tools.run_hybrid512_selected_suite 1>> '$folder/controller.stdout.log' 2>> '$folder/controller.stderr.log'`""
    CurrentDirectory = $root
}
if ($created.ReturnValue -ne 0) { throw 'Successor controller launch failed' }
[ordered]@{pid=$created.ProcessId;started_utc=[DateTime]::UtcNow.ToString('o');module='tools.run_hybrid512_selected_suite'} |
    ConvertTo-Json | Set-Content "$folder/LAUNCH.json" -Encoding UTF8
Get-Content "$folder/LAUNCH.json"
