# One-time Laya setup (separate venv so torch does not mix with the app venv).
# Downloads: Laya source (pinned tag), PyTorch (~3 GB with CUDA), and on first
# server start the Laya checkpoint(s) from Hugging Face (~0.8 GB each).
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup_laya.ps1          # CUDA (RTX 50-series needs cu128)
#   powershell -ExecutionPolicy Bypass -File scripts\setup_laya.ps1 -Cpu     # CPU only
param([switch]$Cpu, [string]$Tag = "v0.5.2")
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$src = Join-Path $root "vendor\laya"
$venv = Join-Path $root ".venv-laya"

if (-not (Test-Path $src)) {
    git clone --depth 1 --branch $Tag https://github.com/NandhaKishorM/laya $src
}
git -C $src rev-parse HEAD | Out-File -Encoding ascii (Join-Path $root "vendor\LAYA_COMMIT.txt")

if (-not (Test-Path $venv)) { uv venv $venv --python 3.12 }
$py = Join-Path $venv "Scripts\python.exe"
if ($Cpu) {
    uv pip install --python $py torch --index-url https://download.pytorch.org/whl/cpu
} else {
    uv pip install --python $py torch --index-url https://download.pytorch.org/whl/cu128
}
uv pip install --python $py -e "$src[serve]"
& $py -c "import laya, torch; print('laya', laya.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
