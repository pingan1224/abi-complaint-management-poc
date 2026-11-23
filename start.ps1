# One-click start: Laya (CPU, fine-tuned checkpoint) + the workbench at http://127.0.0.1:8501
# Run from PowerShell:  powershell -ExecutionPolicy Bypass -File D:\ABI\start.ps1
# Stop: press Ctrl+C in this window (Laya is stopped too).
$root = $PSScriptRoot
Set-Location $root
if (-not $env:OPENAI_API_KEY) { $env:OPENAI_API_KEY = [Environment]::GetEnvironmentVariable("OPENAI_API_KEY", "User") }

function Test-Laya { try { (Invoke-WebRequest http://127.0.0.1:8000/health -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200 } catch { $false } }

$laya = $null
if (-not (Test-Laya)) {
    Write-Host "Starting Laya..."
    $laya = Start-Process powershell -WindowStyle Minimized -PassThru -ArgumentList @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $root "scripts\start_laya.ps1"))
    for ($i = 0; $i -lt 120 -and -not (Test-Laya); $i++) { Start-Sleep 1 }
    if (-not (Test-Laya)) { Write-Error "Laya did not start. See the minimized Laya window."; exit 1 }
}
Write-Host "Laya ready. Opening http://127.0.0.1:8501 (Ctrl+C to stop)"
try {
    if (-not $env:NO_BROWSER) { Start-Job { Start-Sleep 4; Start-Process "http://127.0.0.1:8501" } | Out-Null }
    & (Join-Path $root ".venv\Scripts\streamlit.exe") run (Join-Path $root "app.py") --server.headless true
} finally {
    if ($laya) {
        Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "laya_server_capped" } |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        Stop-Process -Id $laya.Id -Force -ErrorAction SilentlyContinue
    }
}
