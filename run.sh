#!/usr/bin/env bash
# Start the app on localhost. Offline: never installs or downloads anything.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ] || ! .venv/bin/python -c "import streamlit, torch" >/dev/null 2>&1; then
  echo "Environment not installed. Run once: ./install.sh" >&2
  exit 1
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export HF_DATASETS_OFFLINE=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
export NO_ALBUMENTATIONS_UPDATE=1
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

exec .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 "$@"
