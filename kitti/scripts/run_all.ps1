# Reconstruct and package KITTI sequences for the drive-through site, one after another; stops at the first failure.
#   .\kitti\scripts\run_all.ps1 -Kitti kitti\dataset -Site ..\solv3r-site -Seqs 07,03
param(
  [string[]]$Seqs = @("07", "03", "06", "01", "00", "04"),
  [string]$Kitti = "kitti\dataset",          # KITTI odometry root (sequences\, poses\)
  [string]$Site = "site",                    # the site folder (gets data\<seq>\)
  [string]$Out = "outputs\kitti",            # reconstructions (solve.npz, run.json, trajectory.png)
  [string]$Python = "python"
)
# Failures are judged by exit codes: in Windows PowerShell 5.1, "Stop" plus 2>&1 turns any stderr line (warnings) fatal
$ErrorActionPreference = "Continue"
$here = Split-Path $PSScriptRoot             # kitti/
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
foreach ($s in $Seqs) {
  $t0 = Get-Date
  Write-Output "=== seq ${s}: reconstruct ($(Get-Date -Format HH:mm:ss))"
  & $Python -u "$here\offline.py" --kitti $Kitti --seq $s --out "$Out\seq$s" 2>&1 | ForEach-Object { "$_" } |
    Where-Object { $_ -notmatch "HF_TOKEN|unauthenticated" }
  if ($LASTEXITCODE -ne 0) { throw "offline.py failed on seq $s" }
  Write-Output "=== seq ${s}: package ($(Get-Date -Format HH:mm:ss))"
  & $Python -u "$here\site\package.py" "$Out\seq$s\solve.npz" --frames "$Kitti\sequences\$s\image_2" --site $Site --sky-mask 2>&1 |
    ForEach-Object { "$_" } | Where-Object { $_ -notmatch "CUDAExecutionProvider|warnings.warn" }
  if ($LASTEXITCODE -ne 0) { throw "site/package.py failed on seq $s" }
  Write-Output ("=== seq {0}: done in {1:N1} min" -f $s, ((Get-Date) - $t0).TotalMinutes)
}
Write-Output "=== all done ($(Get-Date -Format HH:mm:ss))"
