#!/usr/bin/env bash
# run_all.sh — build, test, cross-check, and benchmark; leaves artifacts local.
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="${TMPDIR:-$PWD/tmp}"
mkdir -p "$TMPDIR" artifacts

echo "============================================================"
echo " BUILD"
echo "============================================================"
./build.sh

echo
echo "============================================================"
echo " C ABI consumer vs Python oracle"
echo "============================================================"
LD_LIBRARY_PATH="$PWD/artifacts" ./artifacts/c_probe

echo
echo "============================================================"
echo " UNIT TESTS (correctness + handoff policy)"
echo "============================================================"
python3 -m unittest -v test_drynet.py test_handoff.py

echo
echo "============================================================"
echo " GOLDEN COMPARISON (native vs per-cell interpreter)"
echo "============================================================"
python3 golden_compare.py

echo
echo "============================================================"
echo " BENCHMARK (64 layers / 200k cells, both layouts, 1 thread)"
echo "============================================================"
python3 bench.py
