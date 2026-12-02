#!/usr/bin/env bash
# Start the Bideo studio and open it in your browser. Extra flags are passed through,
# e.g. ./start.sh --port 8000 --low-ram
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || ./install.sh
exec .venv/bin/python -m bideo serve --open "$@"
