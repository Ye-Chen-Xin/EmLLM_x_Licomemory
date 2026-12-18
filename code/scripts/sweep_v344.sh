#!/usr/bin/env bash
set -eu
export HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
py=.envs/lico-core/bin/python
root=artifacts/v3.4.4
unit=message
if [ "${1:-}" = round ]; then
    unit=round
    root=$root/round
    shift
fi
test "$#" -eq 4
"$py" -m scripts.sweep_v344 --unit "$unit"
mkdir -p "$root/snapshot/"{scripts,lico_events}
cp lico_events/*.py "$root/snapshot/lico_events/"
cp scripts/{sweep_v344.*,context_pilot.py} "$root/snapshot/scripts/"
pids=()
for model in llama qwen; do
    for policy in first_token em_llm; do
        arm=$root/$model/$policy
        (rc=0; CUDA_VISIBLE_DEVICES="$1" "$py" -u -m lico_events segment --offline --conversation c0 --config "$arm/server.yaml" > "$arm/run.log" 2>&1 || rc=$?
         echo "$rc" > "$arm/status"; exit "$rc") &
        pids+=("$!")
        shift
    done
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
echo "$rc" > "$root/exit_status"
exit "$rc"
