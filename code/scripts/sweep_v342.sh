#!/usr/bin/env bash
set -eu
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
test "$#" -gt 0
version=$1
shift
test "$#" -gt 0
dir=artifacts/v3.4.$version
py=.envs/lico-core/bin/python
"$py" -m scripts.sweep_v342 "$version" setup
mkdir -p "$dir/snapshot/"{scripts,lico_events}
cp scripts/*v342.* scripts/report_v340.py scripts/progress_v337.py scripts/sweep_v337.py scripts/view_segments.py scripts/sweep_v333.py "$dir/snapshot/scripts/"
cp lico_events/*.py "$dir/snapshot/lico_events/"
"$py" -u -m scripts.report_v342 "$version" --wait > "$dir/verify.log" 2>&1 &
verifier=$!
pids=()
for slot in 0 1 2; do
    for gpu in "$@"; do
        worker="${gpu}_${slot}"
        (rc=0; CUDA_VISIBLE_DEVICES=$gpu "$py" -u -m scripts.sweep_v342 "$version" "$worker" > "$dir/$worker.log" 2>&1 || rc=$?
        echo "$rc" > "$dir/$worker.status"; exit "$rc") &
        pids+=("$!")
    done
    sleep 3
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$status" > "$dir/exit_status"
wait "$verifier" || exit 1
exit "$status"
