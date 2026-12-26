#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
# Run from code/. Restrict even a detached run to the two physical cards selected at launch.
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=results/locomo10-native-search
py=.envs/lico-core/bin/python
phase=${1:-screen}
[[ $phase == screen || $phase == validate ]] || exit 2
exec 9>"$out/workers.lock"
flock -n 9 || exit 1
pids=()
trap 'for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done' HUP INT TERM EXIT
for gpu in 5 7; do
    read -r uuid free < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free --format=csv,noheader,nounits | tr -d ,)
    (( free >= 30000 )) || exit 3
    (
        ulimit -f 2048
        export CUDA_VISIBLE_DEVICES="$uuid"
        exec "$py" -u -m scripts.locomo_search "$phase"
    ) >> "$out/$phase-$gpu.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
pids=()
if ((status == 0)); then
    if [[ $phase == screen ]]; then step=plan; else step=report; fi
    "$py" -m scripts.report_locomo_search "$step" >> "$out/summary.log" 2>&1 || status=1
fi
echo "$status" > "$out/$phase.exit"
if [[ $phase == screen && $status == 0 ]]; then
    exec 9>&-
    exec bash scripts/locomo_search.sh validate
fi
exit "$status"
