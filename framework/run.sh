#!/bin/bash
# Run the extraction CLI from framework/ with the active Python environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python main.py "$@"
