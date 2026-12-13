$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$BackendDir = Join-Path $RepoRoot "backend"
$FrontendDir = Join-Path $RepoRoot "frontend"

if (-not (Test-Path "$BackendDir\.venv") -or -not (Test-Path "$FrontendDir\node_modules")) {
    throw "Dependencies are not installed. Run scripts\setup.ps1 first."
}

$Backend = "Set-Location '$BackendDir'; .\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000"
$Frontend = "Set-Location '$FrontendDir'; `$env:NEXT_PUBLIC_API_URL = 'http://localhost:8000/api/v1'; npm run dev"

Start-Process powershell -ArgumentList "-NoExit", "-Command", $Backend
Start-Process powershell -ArgumentList "-NoExit", "-Command", $Frontend

Write-Host "API: http://localhost:8000/docs"
Write-Host "App: http://localhost:3000"
