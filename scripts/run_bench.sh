#!/usr/bin/env bash
# One command to: build the C++ benchmark, run it, and run the PyTorch
# parity + head-to-head harness. Exits non-zero if the parity gate fails.
#
#   ./scripts/run_bench.sh            # CPU, eager + torch.compile
#   ./scripts/run_bench.sh --device mps
#   ./scripts/run_bench.sh --no-compile
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"
VENV="$ROOT/.venv"

# ---- Python harness deps ------------------------------------------------------
if [[ ! -x "$VENV/bin/python" ]]; then
    echo ">> setting up venv"
    "$ROOT/scripts/setup_venv.sh"
fi

# ---- Build C++ benchmark + the cppt Python binding ---------------------------
echo ">> configuring + building C++ benchmark and cppt binding"
cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
    -DCPPT_BUILD_PYTHON=ON \
    -DPython_EXECUTABLE="$VENV/bin/python" >/dev/null
cmake --build "$BUILD" --target cppt_bench cppt_py -j >/dev/null
export PYTHONPATH="$BUILD/python${PYTHONPATH:+:$PYTHONPATH}"

echo ">> C++ microbenchmark (pure kernel cost, ns/op)"
mkdir -p "$BUILD/bench_results"
"$BUILD/bench/cppt_bench" \
    --benchmark_out="$BUILD/bench_results/latest.json" \
    --benchmark_out_format=json \
    --benchmark_repetitions=20 \
    --benchmark_min_warmup_time=0.5 \
    --benchmark_report_aggregates_only=true \
    --benchmark_display_aggregates_only=true

# ---- Regression check against stored baseline ---------------------------------
echo
echo ">> regression check vs baseline"
"$VENV/bin/python" "$ROOT/scripts/check_regression.py" \
    --results "$BUILD/bench_results/latest.json" \
    --baseline "$ROOT/bench/baselines/cpu.json" || true

# ---- PyTorch head-to-head + parity gate ---------------------------------------
echo
echo ">> PyTorch head-to-head + parity gate (end-to-end op latency)"
"$VENV/bin/python" "$ROOT/scripts/parity_and_speed.py" --require-cppt "$@"
