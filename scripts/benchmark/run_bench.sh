#!/bin/bash
# Run the SDRF benchmark comparison on existing extractions (no SDRF conversion).
# Activate the project environment first (see the README, "Installation").
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$REPO/outputs/benchmark"
cd "$REPO/framework"
python "$REPO/scripts/benchmark/run_sdrf_benchmark.py" --skip-conversion "$@" >> "$REPO/outputs/benchmark/benchmark_run.log" 2>&1
echo "BENCHMARK FINISHED" >> "$REPO/outputs/benchmark/benchmark_run.log"
