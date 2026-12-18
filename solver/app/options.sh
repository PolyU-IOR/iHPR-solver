#!/bin/sh
# A single public entry with explicit native modes for reproducible measurements.
set -eu
bin=${0%/*}
usage() { echo "Usage: ihpr [--log-level 0..3] [--log-interval N] [--log-width N] --version | model.mps|model.cbf [new-point] | mode file tol seconds steps [new-point]"
          echo "LP with verified extended prices: gpu-lp-extended file.mps tol seconds steps [new-point]"; }
while [ "$#" -gt 0 ]; do
    case "$1" in
      --log-level|--log-interval|--log-width|--log_level|--log_interval|--log_width)
        [ "$#" -ge 2 ] || { usage >&2; exit 2; }
        key=$1; value=$2; shift 2 ;;
      --log-level=*|--log-interval=*|--log-width=*|--log_level=*|--log_interval=*|--log_width=*)
        key=${1%%=*}; value=${1#*=}; shift ;;
      *) break ;;
    esac
    case "$value" in ''|*[!0-9]*) usage >&2; exit 2 ;; esac
    case "$key" in
      *level) export IHPR_LOG_LEVEL="$value" ;;
      *interval) export IHPR_LOG_INTERVAL="$value" ;;
      *width) export IHPR_LOG_WIDTH="$value" ;;
    esac
done
case "$#" in
  1) case "$1" in
       --version|--device) exec "$bin/solve_gpu" "$1" ;;
       -h|--help) usage; exit 0 ;;
     esac ;;
  2|5|6) ;;
  *) usage >&2; exit 2 ;;
esac
