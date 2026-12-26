#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
ulimit -c 0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
queue=(.envs/lico-core/bin/python -B -u -m scripts.event_chunk_queue)
case "${1:-run}" in
    status|chunk|extract|build) exec "${queue[@]}" "$@" ;;
    run) ;;
    *) echo 'usage: bash scripts/run446.sh [run|status|chunk|extract|build]' >&2; exit 2 ;;
esac
d=results/locomo446
mkdir -p "$d"
exec 9>"$d/run.lock"
flock -n 9
exec >>"$d/queue.log" 2>&1
trap 'echo "$?" > "$d/exit_status"' EXIT
echo running > "$d/exit_status"
date -u
"${queue[@]}" extract --max-tokens 6144
"${queue[@]}" build
"${queue[@]}" status
date -u
