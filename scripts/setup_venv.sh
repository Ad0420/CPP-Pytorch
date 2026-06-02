#!/usr/bin/env bash
# Create the Python venv used by the parity/speed harness.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/.venv"

if [[ ! -d "$VENV" ]]; then
    python3 -m venv "$VENV"
fi

"$VENV/bin/pip" install --quiet --upgrade pip
"$VENV/bin/pip" install --quiet torch numpy

echo "venv ready: $VENV"
"$VENV/bin/python" -c "import torch; print('torch', torch.__version__, '| mps', torch.backends.mps.is_available())"
