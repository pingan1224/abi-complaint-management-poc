# Start Laya on http://127.0.0.1:8000 with the fine-tuned checkpoint registered as "laya-ft" (all-products fine-tune by default).
# CPU by default (this machine's GPU drops out under sustained load); pass -Device cuda to try the GPU.
param([string]$Device = "cpu", [string]$Checkpoint = "")
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv-laya\Scripts\python.exe"
if (-not (Test-Path $py)) { Write-Error "Run scripts\setup_laya.ps1 first."; exit 1 }
if (-not $Checkpoint) { $Checkpoint = Join-Path $root "models\allprod-v1-377" }
$env:LAYA_EXTRA_MODEL = "laya-ft=$Checkpoint"
& $py (Join-Path $root "scripts\laya_server_capped.py") --device $Device
