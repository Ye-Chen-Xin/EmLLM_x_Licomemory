#!/usr/bin/env bash
set -eu
export HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
py=.envs/lico-core/bin/python
d=artifacts/v3.4.4/locomo10
if [[ ${LOCOMO344_MODEL:-llama} == qwen ]]; then d=${d}_qwen; fi
"$py" -m scripts.locomo344 setup
mkdir -p "$d/snapshot/"{scripts,lico_events}
cp scripts/{locomo344.*,sweep_v333.py,view_segments.py,report_locomo344.py,progress_locomo344.py,analyze_sm344.py,sm_direction.py} "$d/snapshot/scripts/"
cp lico_events/*.py "$d/snapshot/lico_events/"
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
