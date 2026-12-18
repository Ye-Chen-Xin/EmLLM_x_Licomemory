#!/usr/bin/env bash
set -eu
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
py=.envs/lico-core/bin/python
root=artifacts/context_pilot
test "$#" -eq 3
"$py" -m scripts.context_pilot
pids=()
for arm in local recall full; do
    (CUDA_VISIBLE_DEVICES="$1" "$py" -u -m lico_events segment --offline --conversation c0 --config "$root/$arm/server.yaml" > "$root/$arm/run.log" 2>&1) &
    pids+=("$!")
    shift
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
echo "$rc" > "$root/exit_status"
exit "$rc"
