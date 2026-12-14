#!/usr/bin/env bash
# Wrapper used by systemd: trains + exports ONNX in one shot.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="/var/lib/bookos-ai/venv"

if [[ ! -d "$VENV" ]]; then
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install -U pip
    "$VENV/bin/pip" install -r "$DIR/requirements.txt"
fi

"$VENV/bin/python" "$DIR/train.py"
"$VENV/bin/python" "$DIR/export_onnx.py"
