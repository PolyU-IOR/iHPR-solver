#!/usr/bin/env bash
# Convenience entry point for one job. All numerical work uses the CUDA binary.
set -eu
if [ "$#" -ne 1 ] && [ "$#" -ne 2 ]; then
    echo 'Usage: bash solve.sh MODEL.mps [NEW_OUTPUT.sol]' >&2
    exit 2
fi
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ "$#" -eq 2 ] && { [ -e "$2" ] || [ -L "$2" ]; }; then
    echo 'Refusing to overwrite an existing output.' >&2
    exit 2
fi
if [ "$#" -eq 2 ]; then
    exec timeout --signal=KILL 1000s "$root/cconv/gpu/solve_gpu" gpu "$1" 1e-6 1000 2147483647 "$2"
fi
exec timeout --signal=KILL 1000s "$root/cconv/gpu/solve_gpu" gpu "$1" 1e-6 1000 2147483647
