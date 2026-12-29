#!/usr/bin/env bash
# One-time installation (needs internet). Run ./run.sh afterwards to start the app offline.
#
# macOS: requirements.txt (MPS + CPU).
# Linux / WSL: TORCH_VARIANT=cuda (default when nvidia-smi finds a GPU) installs
# requirements-linux-cuda.txt from the PyTorch CUDA 12.6 index; TORCH_VARIANT=cpu
# installs the CPU-only PyTorch build. Plain requirements.txt is never used on
# Linux: its PyPI torch wheel is a CUDA 13 build. See README, Install.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3.11}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python 3.11 not found. Install it with: brew install python@3.11 (macOS)," >&2
  echo "or use uv instead of this script (README, Install with uv)." >&2
  exit 1
fi

if [ ! -d .venv ]; then
  "$PYTHON" -m venv .venv
fi
PIP=(.venv/bin/python -m pip)
"${PIP[@]}" install --upgrade pip

if [ "$(uname -s)" = "Linux" ]; then
  if [ -z "${TORCH_VARIANT:-}" ]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
      TORCH_VARIANT=cuda
    else
      TORCH_VARIANT=cpu
    fi
  fi
  case "$TORCH_VARIANT" in
    cuda)
      echo "Linux, NVIDIA GPU: installing PyTorch for CUDA 12.6"
      "${PIP[@]}" install -r requirements-linux-cuda.txt --extra-index-url https://download.pytorch.org/whl/cu126
      ;;
    cpu)
      echo "Linux, no NVIDIA GPU: installing the CPU-only PyTorch build"
      "${PIP[@]}" install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
      "${PIP[@]}" install -r requirements.txt
      ;;
    *)
      echo "TORCH_VARIANT must be cuda or cpu, not '$TORCH_VARIANT'" >&2
      exit 1
      ;;
  esac
else
  "${PIP[@]}" install -r requirements.txt
fi
"${PIP[@]}" check

# Pinned upstream code and model weights (HTTPS, checksums verified).
.venv/bin/python scripts/setup_models.py
echo "Installation complete. Start the app with: ./run.sh"
