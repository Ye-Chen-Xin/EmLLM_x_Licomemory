#!/usr/bin/env bash
set -eu
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
if [[ $# != 3 || $1 == "$2" || $2 == "$3" || $1 == "$3" ]]; then
    echo "请指定三张不同的 GPU" >&2
    exit 2
fi
dir=$(.envs/lico-core/bin/python -c 'import yaml; print(yaml.safe_load(open("configs/sweep_v31.yaml"))["output"])')
mkdir -p "$(dirname "$dir")"
mkdir "$dir" || { echo "请在 configs/sweep_v31.yaml 中指定新的输出目录" >&2; exit 1; }
cp configs/sweep_v31.yaml "$dir/server.yaml"
gpus=("${@}")
pids=()
for rank in 0 1 2; do
    CUDA_VISIBLE_DEVICES=${gpus[rank]} .envs/lico-core/bin/python -u -m scripts.sweep_v31 "$rank" > "$dir/$rank.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$status" > "$dir/exit_status"
exit "$status"
