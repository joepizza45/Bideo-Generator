#!/usr/bin/env bash
# One-time setup for macOS / Linux: creates .venv and installs Bideo + the AI engine.
#   ./install.sh                 auto-detects your GPU
#   BIDEO_FORCE_AI=1 ./install.sh   install the AI engine even without an NVIDIA GPU
#   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 ./install.sh   pick another CUDA build
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
  echo "Bideo needs Python 3.10 or newer (found: $("$PY" --version 2>&1 || echo none))."
  exit 1
fi

[ -d .venv ] || "$PY" -m venv .venv
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install --upgrade pip >/dev/null

if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
  echo "Apple Silicon detected: installing PyTorch with Metal (MPS) support (experimental, slow)."
  pip install torch
  pip install -r requirements-ai.txt
elif command -v nvidia-smi >/dev/null 2>&1 || [ "${BIDEO_FORCE_AI:-0}" = "1" ]; then
  echo "Installing PyTorch with CUDA (${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}) ..."
  pip install torch --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
  pip install -r requirements-ai.txt
else
  echo "No NVIDIA GPU found, so only the app (Preview mode) is installed."
  echo "For real AI video without a GPU, use the free Colab/Kaggle notebook (see README)."
  pip install -r requirements.txt
fi

echo
echo "Done! Start Bideo with: ./start.sh"
