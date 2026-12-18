# Before his online session (standing rule): stop the copies' controllers, launchers and bots first (the controllers'
# watchdog would relaunch a closed copy), then close the -nostartupmovies copies. His own game (no such flag), the
# takeover, the Hamilton syncs and the snapshot loops are never touched. -DryRun lists what it would stop.
param([switch]$DryRun)
$py = Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object {
    $_.CommandLine -match 'train_copies\.py|launch_copy\.py|draw_throttle|train\.py --pid' -and
    $_.CommandLine -notmatch 'takeover|hamilton_sync' }
$games = Get-CimInstance Win32_Process -Filter "Name='MK10.exe'" | Where-Object { $_.CommandLine -match 'nostartupmovies' }
$keep = Get-CimInstance Win32_Process -Filter "Name='MK10.exe'" | Where-Object { $_.CommandLine -notmatch 'nostartupmovies' }
foreach ($p in $py) { $c = $p.CommandLine; "{0} python {1}" -f ($(if ($DryRun) { 'would stop' } else { 'stopping' })), ("{0} {1}" -f $p.ProcessId, $c.Substring(0, [Math]::Min(110, $c.Length))) }
if (-not $DryRun) { $py | ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force -Confirm:$false -ErrorAction Stop } catch {} }; Start-Sleep -Seconds 2 }
foreach ($g in $games) { "{0} copy MK10.exe {1}" -f ($(if ($DryRun) { 'would close' } else { 'closing' })), $g.ProcessId }
if (-not $DryRun) { $games | ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force -Confirm:$false -ErrorAction Stop } catch {} } }
foreach ($k in $keep) { "left alone: MK10.exe {0} (his game)" -f $k.ProcessId }
