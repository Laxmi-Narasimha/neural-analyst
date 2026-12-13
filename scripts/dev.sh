#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ ! -x "${ROOT_DIR}/backend/.venv/bin/python" || ! -d "${ROOT_DIR}/frontend/node_modules" ]]; then
  echo "Dependencies are not installed. Run: make setup" >&2
  exit 1
fi

trap 'kill "${BACKEND_PID:-}" 2>/dev/null || true' EXIT INT TERM

cd "${ROOT_DIR}/backend"
.venv/bin/python -m uvicorn app.main:app --reload --port 8000 &
BACKEND_PID=$!

cd "${ROOT_DIR}/frontend"
NEXT_PUBLIC_API_URL="${NEXT_PUBLIC_API_URL:-http://localhost:8000/api/v1}" npm run dev
