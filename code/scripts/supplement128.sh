#!/usr/bin/env bash
set -eu
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
dir=artifacts/v3.1.0/supplement128
mkdir "$dir"
cp scripts/sweep_v31.py lico_events/segment.py configs/sweep_v31.yaml "$dir/"
pids=()
for rank in 0 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=$rank .envs/lico-core/bin/python -u -m scripts.sweep_v31 "$rank" --128 > "$dir/$rank.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$status" > "$dir/exit_status"
exit "$status"
