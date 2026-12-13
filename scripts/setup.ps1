$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")

Push-Location (Join-Path $RepoRoot "backend")
try {
    if (-not (Test-Path ".venv")) { python -m venv .venv }
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
} finally {
    Pop-Location
}

Push-Location (Join-Path $RepoRoot "frontend")
try {
    npm ci
} finally {
    Pop-Location
}
