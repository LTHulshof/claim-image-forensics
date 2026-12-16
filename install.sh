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

# Upstream code is cloned (read-only use) without the licence gate.
.venv/bin/python scripts/setup_models.py --code-only

# Weights are downloaded only when permissions.toml confirms the model licence.
if .venv/bin/python -c "from forensics.gates import licence_confirmed; raise SystemExit(0 if licence_confirmed() else 1)"; then
  .venv/bin/python scripts/setup_models.py
else
  echo "Model weights not downloaded: usage permission not confirmed in permissions.toml (see README)."
fi
echo "Installation complete. Start the app with: ./run.sh"
