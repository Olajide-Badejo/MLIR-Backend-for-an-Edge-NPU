# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
# Stops the N0 Ninja run if committed memory nears the commit limit, so the build never starves the rest of the laptop.
# Samples every 5 s, keeps the highest committed value in watchdog-peak.txt, and stops when C:\dev\n0\logs\watchdog.stop exists.
$log = "C:\dev\n0\logs\watchdog.log"; $peakFile = "C:\dev\n0\logs\watchdog-peak.txt"; $peak = 0
if (Test-Path $peakFile) { $peak = [int]((Get-Content $peakFile).Split(",")[1]) }
while (-not (Test-Path "C:\dev\n0\logs\watchdog.stop")) {
  $perf = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
  $committed = [math]::Round($perf.CommittedBytes / 1MB); $limit = [math]::Round($perf.CommitLimit / 1MB)
  if ($committed -gt $peak) { $peak = $committed; "{0},{1},{2}" -f (Get-Date).ToUniversalTime().ToString("s"), $peak, $limit | Out-File -Encoding ascii $peakFile }
  if ($committed -gt ($limit - 2500)) {
    $n = Get-CimInstance Win32_Process -Filter "Name='ninja.exe'" | Where-Object { $_.CommandLine -like '*C:\dev\n0\build\cip*' }
    foreach ($p in $n) { taskkill /PID $p.ProcessId /T /F | Out-Null; "{0} committed {1} of {2} MB: stopped ninja {3}" -f (Get-Date).ToUniversalTime().ToString("s"), $committed, $limit, $p.ProcessId | Out-File -Append -Encoding ascii $log }
  }
  Start-Sleep -Seconds 5
}
