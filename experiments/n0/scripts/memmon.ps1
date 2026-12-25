# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
# Samples memory use every 20 s while the N0 build runs; stops when C:\dev\n0\logs\memmon.stop exists.
$out = "C:\dev\n0\logs\mem.csv"
if (-not (Test-Path $out)) { "utc,avail_mb,committed_mb,commit_limit_mb,cl_count,cl_ws_mb,cl_max_ws_mb,link_ws_mb,build_dir_gb" | Out-File -Encoding ascii $out }
$i = 0
while (-not (Test-Path "C:\dev\n0\logs\memmon.stop")) {
  $os = Get-CimInstance Win32_OperatingSystem
  $perf = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
  $cl = @(Get-Process cl -ErrorAction SilentlyContinue)
  $ln = @(Get-Process link -ErrorAction SilentlyContinue)
  $clws = ($cl | Measure-Object WorkingSet64 -Sum).Sum / 1MB
  $clmax = ($cl | Measure-Object WorkingSet64 -Maximum).Maximum / 1MB
  $lnws = ($ln | Measure-Object WorkingSet64 -Sum).Sum / 1MB
  $gb = ""
  if ($i % 30 -eq 0) { $gb = [math]::Round(((Get-ChildItem C:\dev\n0\build -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum / 1GB), 2) }
  "{0},{1},{2},{3},{4},{5:F0},{6:F0},{7:F0},{8}" -f (Get-Date).ToUniversalTime().ToString("s"), $perf.AvailableMBytes, [math]::Round($perf.CommittedBytes/1MB), [math]::Round($perf.CommitLimit/1MB), $cl.Count, $clws, $clmax, $lnws, $gb | Out-File -Append -Encoding ascii $out
  $i++
  Start-Sleep -Seconds 20
}
