$ErrorActionPreference = "Stop"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
