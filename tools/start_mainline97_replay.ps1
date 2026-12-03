param([ValidateSet('core','archive','publication','dev_admission')][string]$Lane='core')
$ErrorActionPreference='Stop'
$root='D:/code/Xin/ISRJ_222'
if ($env:COMPUTERNAME -ne 'DESKTOP-RFFERM3') { throw 'Server B only' }
$module="tools.mainline97_$Lane"
$folder=Join-Path $root "outputs/mainline_seed97_epoch512_20261203/$Lane"
New-Item -ItemType Directory -Force -Path $folder | Out-Null
$pattern='-m '+[regex]::Escape($module)+' --controller(?:\s|$)'
$live=Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match $pattern }
if ($live) { $live | Select-Object ProcessId,ParentProcessId | ConvertTo-Json; return }
if (Test-Path -LiteralPath "$folder/QUEUE_STATUS.json") { if ((Get-Content -Raw "$folder/QUEUE_STATUS.json" | ConvertFrom-Json).state -eq 'COMPLETE') { Write-Output 'Already complete'; return } }
$cmd="powershell.exe -NoProfile -WindowStyle Hidden -Command `"Set-Location '$root'; & '$root/.venv/Scripts/python.exe' -u -m $module --controller 1>> '$folder/controller.stdout.log' 2>> '$folder/controller.stderr.log'`""
$job=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine=$cmd;CurrentDirectory=$root }
if ($job.ReturnValue -ne 0) { throw 'Detached launch failed' }
[ordered]@{launcher_pid=$job.ProcessId;module=$module;utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json | Set-Content -Encoding utf8 "$folder/LAUNCH.json"
Get-Content "$folder/LAUNCH.json"
