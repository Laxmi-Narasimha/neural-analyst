#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${1:-python3}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! "${PYTHON_BIN}" -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 12))' 2>/dev/null; then
  echo "Python 3.11 or 3.12 is required (tried: ${PYTHON_BIN}). Choose one with: make setup PYTHON=python3.12" >&2
  exit 1
fi

cd "${ROOT_DIR}/backend"
[[ -d .venv ]] || "${PYTHON_BIN}" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-dev.txt

cd "${ROOT_DIR}/frontend"
npm ci
