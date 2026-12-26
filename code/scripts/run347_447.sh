#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
ulimit -c 0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=results/locomo347-447
queue=(.envs/lico-core/bin/python -B -u -m scripts.eventlens_queue)
eval_queue=(.envs/lico-core/bin/python -B -u -m scripts.eventlens_eval)
case "${1:-status}" in
  prepare)
    .envs/lico-core/bin/python -B -u -m scripts.eventlens_boundaries
    exec "${queue[@]}" prepare ;;
  summary|extraction) exec "${queue[@]}" "$1" >> "$d/$1.log" 2>&1 ;;
  status)
    "${queue[@]}" status
    exec "${eval_queue[@]}" status ;;
  downstream)
    d="$d/downstream"
    mkdir -p "$d"
    exec 8>"$d/eval.lock"
    flock -n 8
    exec 9>"$d/build.lock"
    flock -s 9
    if [[ ! -s "$d/graphs.json" || "$(cat "$d/build.exit")" != 0 ]]; then
      flock -u 9
      bash scripts/build347_447.sh
      flock -s 9
    fi
    bash scripts/retrieve347_447.sh
    for action in qa judge; do
      trap 'echo "$?" > "$d/$action.exit"' EXIT
      echo running > "$d/$action.exit"
      if [[ "$action" == judge ]]; then export CUDA_VISIBLE_DEVICES=''; fi
      "${eval_queue[@]}" "$action" >>"$d/$action.log" 2>&1
      echo 0 > "$d/$action.exit"
      trap - EXIT
    done ;;
  *) echo 'usage: bash scripts/run347_447.sh [prepare|summary|extraction|downstream|status]' >&2; exit 2 ;;
esac
