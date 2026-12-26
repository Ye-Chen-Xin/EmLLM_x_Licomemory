#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
ulimit -c 0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=results/locomo347-447/downstream
mkdir -p "$d"
py=(.envs/lico-core/bin/python -B -u -m)
exec 9>"$d/build.lock"
flock -n 9
exec >> "$d/build.log" 2>&1
trap 'echo "$?" > "$d/build.exit"' EXIT
echo running > "$d/build.exit"
"${py[@]}" scripts.eventlens_graphs
