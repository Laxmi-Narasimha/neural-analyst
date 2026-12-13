param(
    [switch]$Celery,
    [switch]$Minio,
    [switch]$Detach
)

$ErrorActionPreference = "Stop"
Push-Location (Resolve-Path (Join-Path $PSScriptRoot ".."))

try {
    if (-not (Test-Path "backend\.env")) {
        Copy-Item "backend\.env.example" "backend\.env"
        Write-Host "Created backend\.env. Add a model provider key there to enable the LLM planner."
    }

    $ComposeArgs = @("compose", "-f", "docker-compose.yml")
    if ($Celery) { $ComposeArgs += @("-f", "docker-compose.celery.yml") }
    if ($Minio) { $ComposeArgs += @("-f", "docker-compose.minio.yml") }
    $ComposeArgs += @("up", "--build")
    if ($Detach) { $ComposeArgs += "-d" }

    Write-Host "App: http://localhost:3000"
    Write-Host "API: http://localhost:8000/docs"
    docker @ComposeArgs
} finally {
    Pop-Location
}
