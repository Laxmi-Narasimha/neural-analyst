#!/usr/bin/env bash
# Usage: scripts/self_host.sh [--celery] [--minio] [--detach]
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

FILES=(-f docker-compose.yml)
UP_ARGS=(up --build)

for arg in "$@"; do
  case "$arg" in
    --celery) FILES+=(-f docker-compose.celery.yml) ;;
    --minio) FILES+=(-f docker-compose.minio.yml) ;;
    -d|--detach) UP_ARGS+=(-d) ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

if [[ ! -f backend/.env ]]; then
  cp backend/.env.example backend/.env
  echo "Created backend/.env. Add a model provider key there to enable the LLM planner."
fi

echo "App: http://localhost:3000"
echo "API: http://localhost:8000/docs"
exec docker compose "${FILES[@]}" "${UP_ARGS[@]}"
