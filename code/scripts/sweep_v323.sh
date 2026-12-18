#!/usr/bin/env bash
set -eu
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
dir=artifacts/v3.2.3
py=.envs/lico-core/bin/python
"$py" -m scripts.sweep_v323 setup
mkdir -p "$dir/snapshot/"{scripts,lico_events}
cp scripts/*v323.* "$dir/snapshot/scripts/"
cp lico_events/*.py "$dir/snapshot/lico_events/"
pids=()
for slot in 0 1 2; do
    for gpu in 0 1 2 3 4 6 7; do
        worker="${gpu}_${slot}"
        (rc=0; CUDA_VISIBLE_DEVICES=$gpu "$py" -u -m scripts.sweep_v323 "$worker" > "$dir/$worker.log" 2>&1 || rc=$?
        echo "$rc" > "$dir/$worker.status"; exit "$rc") &
        pids+=("$!")
    done
    sleep 3
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$status" > "$dir/exit_status"
exit "$status"
