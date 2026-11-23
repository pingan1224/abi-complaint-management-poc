# Start the workbench at http://127.0.0.1:8501 . Reads OPENAI_API_KEY etc. from the environment or .env.
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
& (Join-Path $root ".venv\Scripts\streamlit.exe") run app.py
