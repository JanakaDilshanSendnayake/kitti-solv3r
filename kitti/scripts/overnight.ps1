# Overnight benchmark run: download the missing KITTI sequences, run offline + streaming on them, redo the analyses for
# all sequences, rebuild the results page, then put the PC to sleep. Run it in your OWN PowerShell window:
#
#   cd C:\Users\janak\Documents\solv3r\repo
#   powershell -ExecutionPolicy Bypass -File kitti\scripts\overnight.ps1
#
# Re-running is safe: finished downloads and runs are skipped. Ctrl+C stops it (also during the sleep countdown).
# Test without downloading or sleeping:  ... -File kitti\scripts\overnight.ps1 -Seqs 04 -SkipDownload -NoSleep
param(
  [string[]]$Seqs = @("02", "05", "08", "09"),
  [string]$Repo = "C:\Users\janak\Documents\solv3r\repo",
  [string]$Python = "C:\Users\janak\Documents\solv3r\.venv\Scripts\python.exe",
  [string]$Kitti = "C:\Users\janak\Documents\solv3r\kitti",                       # colour frames (gets dataset\)
  [string]$Lidar = "C:\Users\janak\OneDrive\Documents\GitHub\dataset",             # velodyne + calib + all poses
  [string]$Site = "C:\Users\janak\Documents\kitti-solv3r",
  [switch]$SkipDownload,
  [switch]$NoSleep,
  [ValidateSet("Hibernate", "Sleep")][string]$Mode = "Hibernate",   # this laptop has Modern Standby (S0), which a script
                                                                    # cannot enter reliably; hibernate is reliable and
                                                                    # resumes exactly where you left off
  [int]$SleepCountdown = 120
)
$ErrorActionPreference = "Continue"
Set-Location $Repo
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$stamp = Get-Date -Format "yyyy-MM-dd_HHmm"
New-Item -ItemType Directory -Force outputs\bench | Out-Null
$log = Join-Path $Repo "outputs\bench\overnight_$stamp.log"
$summary = Join-Path $Repo "outputs\bench\overnight_$stamp.summary.txt"
$results = [ordered]@{}
$t0 = Get-Date

function Say($msg) { $line = "[{0}] {1}" -f (Get-Date -Format HH:mm:ss), $msg; Write-Host $line -ForegroundColor Cyan; Add-Content $log $line }
function Run($name, [string[]]$argList) {
  Say "START $name"
  $s = Get-Date
  # every line goes to the log; progress lines also to the screen (Write-Host, so they are not part of the return value)
  & $Python -u @argList 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -notmatch "unauthenticated|HF_TOKEN|CUDAExecutionProvider|warnings.warn" } |
    ForEach-Object { Add-Content $log $_; if ($_ -match "window \d+/\d+|frame \d+/|t_rel|files,|Done|wrote|Traceback|Error|^seq ") { Write-Host "    $_" } }
  $ok = ($LASTEXITCODE -eq 0)
  $mins = ((Get-Date) - $s).TotalMinutes
  $results[$name] = ("{0} ({1:N0} min)" -f $(if ($ok) { "ok" } else { "FAILED, exit $LASTEXITCODE" }), $mins)
  Say ("{0} {1} after {2:N1} min" -f $(if ($ok) { "DONE  " } else { "FAILED" }), $name, $mins)
  return $ok
}

# keep the PC awake while this script runs (like a video player); released automatically when it exits
Add-Type -Namespace Power -Name Awake -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][Power.Awake]::SetThreadExecutionState([uint32]"0x80000001")          # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
Say "Overnight benchmark: sequences $($Seqs -join ', '); log $log"

try {
  # ---- 1. download (resumable; retried if the connection drops)
  if (-not $SkipDownload) {
    $ok = $false
    for ($try = 1; $try -le 4 -and -not $ok; $try++) {
      $ok = Run "download $($Seqs -join ',') (try $try)" @("kitti\download.py", ($Seqs -join ","), "--stride", "2", "--out", $Kitti)
      if (-not $ok) { Start-Sleep -Seconds 60 }
    }
    if (-not $ok) { Say "Download failed 4 times: continuing with whatever is on disk" }
  }
  # the ground-truth poses of every sequence must be next to the frames
  foreach ($s in $Seqs) {
    $p = "$Kitti\dataset\poses\$s.txt"
    if (-not (Test-Path $p)) { Copy-Item "$Lidar\poses\$s.txt" $p -ErrorAction SilentlyContinue }
  }

  # ---- 2. offline (main result), then 3. streaming, per sequence; finished runs are skipped
  foreach ($s in $Seqs) {
    if (-not (Test-Path "$Kitti\dataset\sequences\$s\image_2")) { Say "seq ${s}: no frames on disk, skipped"; $results["offline $s"] = "skipped (no frames)"; continue }
    if (Test-Path "outputs\bench\offline\seq$s\run.json") { Say "seq ${s}: offline already done"; $results["offline $s"] = "already done" }
    else { [void](Run "offline $s" @("kitti\offline.py", "--kitti", "$Kitti\dataset", "--seq", $s, "--out", "outputs\bench\offline\seq$s")) }
  }
  foreach ($s in $Seqs) {
    if (-not (Test-Path "$Kitti\dataset\sequences\$s\image_2")) { $results["streaming $s"] = "skipped (no frames)"; continue }
    $rj = "outputs\bench\stream\seq$s\run.json"
    if ((Test-Path $rj) -and ((Get-Content $rj | ConvertFrom-Json).finished -eq $true)) { Say "seq ${s}: streaming already done"; $results["streaming $s"] = "already done" }
    else { [void](Run "streaming $s" @("kitti\streaming.py", "--kitti", "$Kitti\dataset", "--seq", $s, "--stride", "2", "--config", "L8", "--out", "outputs\bench\stream\seq$s", "--log-every", "500")) }
  }

  # ---- 4. analyses over every sequence run so far, then the results page
  [void](Run "drift analysis" @("kitti\benchmark\drift.py", "--kitti", $Lidar, "--runs", "outputs\bench\offline", "--out", "outputs\bench\drift"))
  [void](Run "offline vs streaming scale" @("kitti\benchmark\segment_scale.py", "--kitti", $Lidar, "--offline", "outputs\bench\offline", "--stream", "outputs\bench\stream", "--out", "outputs\bench\segment_scale"))
  [void](Run "depth vs LiDAR" @("kitti\benchmark\depth_lidar.py", "--runs", "outputs\bench\offline", "--images", "$Kitti\dataset", "--lidar", $Lidar, "--every", "10", "--out", "outputs\bench\depth"))
  [void](Run "tables" @("kitti\benchmark\tables.py", "--kitti", $Lidar, "--offline", "outputs\bench\offline", "--stream", "outputs\bench\stream", "--out", "outputs\bench\tables.md"))
  [void](Run "results page" @("kitti\benchmark\build_results_page.py", "--bench", "outputs\bench", "--kitti", $Lidar, "--site", $Site))
}
finally {
  $total = ((Get-Date) - $t0).TotalHours
  $lines = @("Overnight benchmark ${stamp}: $($Seqs -join ', ')", ("Total {0:N1} h, finished {1}" -f $total, (Get-Date -Format "yyyy-MM-dd HH:mm")), "")
  $lines += $results.GetEnumerator() | ForEach-Object { "{0,-34} {1}" -f $_.Key, $_.Value }
  $lines += "", "Full log: $log"
  Set-Content $summary $lines -Encoding utf8
  Write-Host ""; $lines | ForEach-Object { Write-Host $_ }
  [void][Power.Awake]::SetThreadExecutionState([uint32]"0x80000000")        # back to normal power behaviour
}

# ---- 5. hibernate / sleep (cancel with Ctrl+C during the countdown)
if ($NoSleep) { Say "NoSleep: not sleeping (test run)"; exit 0 }
$verb = $Mode.ToLower()
Say "Going to $verb in $SleepCountdown s. Press Ctrl+C to cancel."
for ($i = $SleepCountdown; $i -gt 0; $i -= 10) { Write-Host "  $verb in $i s..."; Start-Sleep -Seconds 10 }
Say "Going to $verb now."
if ($Mode -eq "Hibernate") {
  shutdown.exe /h                                                   # saves the session to disk and powers off
} else {
  Add-Type -AssemblyName System.Windows.Forms
  [void][System.Windows.Forms.Application]::SetSuspendState([System.Windows.Forms.PowerState]::Suspend, $false, $false)
}
