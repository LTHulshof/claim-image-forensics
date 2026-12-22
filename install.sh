#!/usr/bin/env bash
# One-time installation (needs internet). Run ./run.sh afterwards to start the app offline.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3.11}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python 3.11 not found. Install it with: brew install python@3.11" >&2
  exit 1
fi

if [ ! -d .venv ]; then
  "$PYTHON" -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check

# Pinned upstream code and model weights (HTTPS, checksums verified).
.venv/bin/python scripts/setup_models.py
echo "Installation complete. Start the app with: ./run.sh"
