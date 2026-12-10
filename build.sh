#!/usr/bin/env bash
# build.sh — build the native kernel and the C ABI probe into artifacts/.
# Keeps all build output under /workspace (the overlay root is tiny/full,
# so TMPDIR is redirected here too).
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="${TMPDIR:-$PWD/tmp}"
mkdir -p "$TMPDIR" artifacts

# Real gcc: /usr/local/bin/cc is a container wrapper that rejects linker
# args, so point rustc at the real toolchain explicitly.
CC_BIN="${CC_BIN:-/usr/bin/gcc-12}"

echo "[1/2] rustc -> artifacts/libdrynet.so"
rustc --edition 2021 --crate-type cdylib \
      -C opt-level=3 -C panic=abort -C codegen-units=1 \
      -C linker="$CC_BIN" \
      src/lib.rs -o artifacts/libdrynet.so

echo "[2/2] gcc  -> artifacts/c_probe (C ABI consumer)"
"$CC_BIN" -O2 c_probe.c -Lartifacts -ldrynet \
         -Wl,-rpath,"$PWD/artifacts" -o artifacts/c_probe

echo "done. artifacts:"
ls -la artifacts/libdrynet.so artifacts/c_probe
