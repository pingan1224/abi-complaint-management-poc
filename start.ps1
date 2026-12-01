# One-click start: Laya (fine-tuned, all products) on CPU + the workbench.
#   powershell -ExecutionPolicy Bypass -File D:\ABI\start.ps1                    # + Qwen 32B drafting  -> http://127.0.0.1:8501
#   powershell -ExecutionPolicy Bypass -File D:\ABI\start.ps1 -Drafter chatgpt   # + ChatGPT drafting   -> http://127.0.0.1:8502
# Both can run at the same time (they share one Laya server). Stop: Ctrl+C in this window.
param([ValidateSet("qwen32b", "chatgpt")][string]$Drafter = "chatgpt", [int]$Port = 0)
$root = $PSScriptRoot
Set-Location $root
if (-not $Port) { $Port = if ($Drafter -eq "chatgpt") { 8502 } else { 8501 } }
$env:WORKBENCH_PRESET = $Drafter
foreach ($k in "OPENAI_API_KEY", "DRAFT_API_KEY") {
    if (-not (Get-Item "env:$k" -ErrorAction SilentlyContinue)) { Set-Item "env:$k" ([Environment]::GetEnvironmentVariable($k, "User")) }
}

function Test-Laya { try { (Invoke-WebRequest http://127.0.0.1:8000/health -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200 } catch { $false } }

$laya = $null
if (-not (Test-Laya)) {
    Write-Host "Starting Laya..."
    $laya = Start-Process powershell -WindowStyle Minimized -PassThru -ArgumentList @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $root "scripts\start_laya.ps1"))
    for ($i = 0; $i -lt 120 -and -not (Test-Laya); $i++) { Start-Sleep 1 }
    if (-not (Test-Laya)) { Write-Error "Laya did not start. See the minimized Laya window."; exit 1 }
}
$url = "http://127.0.0.1:$Port"
Write-Host "Laya ready. Drafting with $Drafter. Opening $url (Ctrl+C to stop)"
try {
    if (-not $env:NO_BROWSER) { Start-Job -ArgumentList $url { param($u) Start-Sleep 4; Start-Process $u } | Out-Null }
    & (Join-Path $root ".venv\Scripts\streamlit.exe") run (Join-Path $root "app.py") --server.headless true --server.port $Port
} finally {
    if ($laya) {
        Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "laya_server_capped" } |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        Stop-Process -Id $laya.Id -Force -ErrorAction SilentlyContinue
    }
}
