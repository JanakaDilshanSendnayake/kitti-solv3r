# Ablations: one change at a time from the frozen offline protocol, on every sequence, then the drift analysis of each.
#   trim3   joins fitted on the middle of the overlap only (--join-trim 3)
#   calls32 32 solver calls instead of 16
# Re-running is safe: finished runs are skipped. Run it in your own PowerShell window:
#   powershell -ExecutionPolicy Bypass -File kitti\scripts\ablations.ps1
param(
  [string[]]$Seqs = @("04", "10", "03", "09", "07", "06", "01", "05", "02", "08", "00"),   # short ones first
  [string[]]$Variants = @("trim3", "calls32"),
  [string]$Repo = "C:\Users\janak\Documents\solv3r\repo",
  [string]$Python = "C:\Users\janak\Documents\solv3r\.venv\Scripts\python.exe",
  [string]$Kitti = "C:\Users\janak\Documents\solv3r\kitti\dataset",
  [string]$Lidar = "C:\Users\janak\OneDrive\Documents\GitHub\dataset"
)
$ErrorActionPreference = "Continue"
Set-Location $Repo
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$root = "outputs\bench\ablation"
New-Item -ItemType Directory -Force $root | Out-Null
$log = Join-Path $Repo "$root\ablations.log"                  # UTF-8 (cmd redirection), one line per event
function Say($msg) { $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg; Write-Host $line -ForegroundColor Cyan; [IO.File]::AppendAllText($log, "$line`r`n") }
$extra = @{ "trim3" = "--join-trim 3"; "calls32" = "--calls 32" }

Add-Type -Namespace Power -Name Awake -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][Power.Awake]::SetThreadExecutionState([uint32]"0x80000001")      # keep the PC awake while this runs
try {
  Say "ablations: $($Variants -join ', ') on $($Seqs -join ', ')"
  foreach ($v in $Variants) {
    foreach ($s in $Seqs) {
      $out = "$root\$v\seq$s"
      if (Test-Path "$out\run.json") { Say "$v $s already done"; continue }
      New-Item -ItemType Directory -Force $out | Out-Null
      $t0 = Get-Date
      cmd /c "`"$Python`" -u kitti\offline.py --kitti `"$Kitti`" --seq $s --out $out $($extra[$v]) > $out\log.txt 2>&1"
      $ok = $LASTEXITCODE -eq 0
      $tr = if ($ok) { "t_rel {0:N2} %" -f ((Get-Content "$out\run.json" -Raw | ConvertFrom-Json).scores.t_rel_percent) } else { "FAILED (exit $LASTEXITCODE), see $out\log.txt" }
      Say ("{0} {1}: {2} after {3:N1} min" -f $v, $s, $tr, ((Get-Date) - $t0).TotalMinutes)
    }
    cmd /c "`"$Python`" -u kitti\benchmark\drift.py --kitti `"$Lidar`" --runs $root\$v --out $root\${v}_drift > $root\${v}_drift.log 2>&1"
    Say "$v drift analysis: exit $LASTEXITCODE"
  }
  Say "ALL DONE"
}
finally { [void][Power.Awake]::SetThreadExecutionState([uint32]"0x80000000") }
