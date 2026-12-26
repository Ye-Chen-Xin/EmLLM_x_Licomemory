#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
ulimit -c 0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=results/locomo345-445-v6
mkdir -p "$d"
extend=0
if [[ "${1:-}" == extend ]]; then
    extend=1
    set -- evaluate
fi
case "${1:-status}" in
  retrieve) module=scripts.v6_window_retrieve ;;
  evaluate) module=scripts.v6_window_eval; export CUDA_VISIBLE_DEVICES='' ;;
  status) exec .envs/lico-core/bin/python -B -u -m scripts.v6_window_eval status ;;
  *) echo 'usage: bash scripts/run345_445_v6.sh [retrieve|evaluate|extend|status]' >&2; exit 2 ;;
esac
exec 8>"$d/$1.lock"
if (( extend )); then
    # One-time handoff. Keep the original worker alive and the same cumulative ledger.
    exec 9>"$d/extension.lock"
    flock -n 9
    echo '{"status":"waiting","limit":15400}' > "$d/extension.json"
    flock 8
    if [[ "$(cat "$d/evaluate.exit")" != 2 ]] ||
       ! tail -n 1 "$d/evaluate.log" | grep -Eq ' PAUSED (credit limit reached|queue paused)$' ||
       ! grep -q '"limit":13563,' "$d/credits.json"; then
        echo '{"status":"not needed"}' > "$d/extension.json"
        exit 0
    fi
    echo '{"status":"resuming","limit":15400}' > "$d/extension.json"
else
    flock -n 8
fi
exec >>"$d/$1.log" 2>&1
trap 'echo "$?" > "$d/$1.exit"' EXIT
echo running > "$d/$1.exit"
.envs/lico-core/bin/python -B -u -m "$module"
