$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")

python -c "import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 12))"
if ($LASTEXITCODE) { throw "Python 3.11 or 3.12 is required." }

Push-Location (Join-Path $RepoRoot "backend")
try {
    if (-not (Test-Path ".venv")) { python -m venv .venv }
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
    if ($LASTEXITCODE) { throw "Installing the Python packages failed." }
} finally {
    Pop-Location
}

Push-Location (Join-Path $RepoRoot "frontend")
try {
    npm ci
    if ($LASTEXITCODE) { throw "Installing the frontend packages failed." }
} finally {
    Pop-Location
}
