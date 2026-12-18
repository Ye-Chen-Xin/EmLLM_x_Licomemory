#!/usr/bin/env bash
set -eu
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
dir=artifacts/v3.2.1
mkdir -p "$dir"
gpus=(0 1 2 3 4 6 7)
groups=(b128_C b256_C b512_C b1024_C b2048_C round_C message_C)
pids=()
for i in "${!groups[@]}"; do
    group=${groups[i]}
    (rc=0; CUDA_VISIBLE_DEVICES=${gpus[i]} .envs/lico-core/bin/python -u -m scripts.sweep_v321 "$group" >> "$dir/$group.log" 2>&1 || rc=$?
    echo "$rc" > "$dir/$group.status"; exit "$rc") &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$status" > "$dir/exit_status"
exit "$status"
