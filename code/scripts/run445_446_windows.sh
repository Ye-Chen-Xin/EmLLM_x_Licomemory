#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
ulimit -c 0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES='' CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cmd=(.envs/lico-core/bin/python -B -u -m scripts.event_window_queue)
d=results/locomo445-446-windows
case "${1:-run}" in
    status) exec "${cmd[@]}" status ;;
    run|resume) ;;
    *) echo "usage: bash scripts/run445_446_windows.sh [run|resume|status]" >&2; exit 2 ;;
esac
mkdir -p "$d"
exec 9>"$d/run.lock"
flock -n 9
exec >>"$d/queue.log" 2>&1
trap 'rc=$?; echo "$rc" > "$d/exit_status"; echo "$(date -u --iso-8601=seconds) EXIT $rc"' EXIT
echo running > "$d/exit_status"
date -u
if [[ ${1:-run} == run ]]; then
    "${cmd[@]}" chunk
else
    test -s "$d/plan.json"
fi
for step in extract build audit status; do
    "${cmd[@]}" "$step"
done
