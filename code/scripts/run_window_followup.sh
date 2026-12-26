#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
ulimit -c 0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=results/locomo345-445-v5-346-446-v6
mkdir -p "$d"
queue=(.envs/lico-core/bin/python -B -u -m scripts.window_followup)
case "${1:-status}" in
  retrieve) ;;
  evaluate) export CUDA_VISIBLE_DEVICES='' ;;
  status|audit) exec "${queue[@]}" "${1:-status}" ;;
  *) echo 'usage: bash scripts/run_window_followup.sh [retrieve|evaluate|status|audit]' >&2; exit 2 ;;
esac
exec 8>"$d/$1.lock"
flock -n 8
exec >>"$d/$1.log" 2>&1
trap 'echo "$?" > "$d/$1.exit"' EXIT
echo running > "$d/$1.exit"
if [[ $1 == retrieve ]]; then "${queue[@]}" snapshot; fi
"${queue[@]}" "$1"
