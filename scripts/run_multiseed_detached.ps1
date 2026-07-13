# Detached multiseed runner — launched via a Windows Scheduled Task so it survives
# Claude Code session teardown (its parent is the Task Scheduler service, not the harness).
# Resumable + checkpointed; safe to re-run.
$ErrorActionPreference = "Continue"
$root = "C:\Users\ziyou.tian\Desktop\Tomato Data FL"
$env:PYTHONPATH = $root
Set-Location $root
$log = Join-Path $root "00_eda\multiseed_detached.log"

"==== START $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ====" | Out-File -Append $log
python scripts\run_multiseed.py --resume --skip-preflight --seeds 3 *>> $log
"==== COLD DONE $(Get-Date -Format 'HH:mm:ss') ====" | Out-File -Append $log
python scripts\run_arnab_multiseed.py --resume --skip-preflight --seeds 3 *>> $log
"==== ALL DONE $(Get-Date -Format 'HH:mm:ss') ====" | Out-File -Append $log
