#!/usr/bin/env bash
set -eu
export LOCOMO345=1 LOCOMO344_MODEL="$1"
shift
export HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
py=.envs/lico-core/bin/python
d=artifacts/v3.4.5/locomo10
if [[ $LOCOMO344_MODEL == qwen ]]; then d=${d}_qwen; fi
[[ $# -gt 0 && ! -e $d ]] || exit 2
"$py" -m scripts.locomo344 setup
mkdir -p "$d/snapshot/"{scripts,lico_events,locks}
cp scripts/{run345.sh,locomo344.py,sweep_v333.py,view_segments.py,progress_locomo344.py} "$d/snapshot/scripts/"
cp lico_events/*.py "$d/snapshot/lico_events/"
cp locks/pre_contiguity.json "$d/snapshot/locks/"
pids=()
for slot in 0 1 2; do
 for gpu in "$@"; do
    w=worker_${gpu}_$slot
    (rc=0; CUDA_VISIBLE_DEVICES=$gpu "$py" -u -m scripts.locomo344 "$w" > "$d/$w.log" 2>&1 || rc=$?
    echo "$rc" > "$d/$w.status"; exit "$rc") &
    pids+=("$!")
 done
 sleep 3
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
echo "$rc" > "$d/exit_status"
exit "$rc"
