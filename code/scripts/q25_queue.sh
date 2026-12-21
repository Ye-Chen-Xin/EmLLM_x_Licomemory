#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
CONFIG=${CONFIG:-configs/q25_fixed.yaml}
source scripts/common.sh
logs="$ROOT/q25_logs"
mkdir -p "$logs"
exec 9>"$logs/lock"
flock -n 9 || exit 2
exec > >(tee -a "$logs/queue.log") 2>&1
py=.envs/lico-core/bin/python
assignments=("2 6" "4 7" "5 8 1" "9 3 0")
worker() {
 local profile=$1 gpu=$2 idx=$3 n
 export CUDA_VISIBLE_DEVICES="$gpu"
 "$py" -c 'import torch; assert torch.cuda.device_count()==1; print(torch.cuda.get_device_name(0))'
 for n in ${assignments[$idx]}; do
  echo "$(date -Is) $profile GPU$gpu c$n"
  "$py" -m lico_events prepare --config "$CONFIG" --conversation "c$n" --resume
  "$py" -m lico_events segment --config "$CONFIG" --conversation "c$n" --profile "$profile" --modes S SM SC --offline --resume
 done
}
launch() {
 local i gpu file
 for i in 0 1 2 3; do
  gpu=$((i+$2))
  file="$logs/$1-gpu$gpu"
  (
   trap 'echo "exit=$? $(date -Is)" > "$file.status"' EXIT
   echo running > "$file.status"
   worker "$1" "$gpu" "$i"
  ) >>"$file.log" 2>&1 &
  jobs_list+=("$!")
 done
}
finish_wave() {
 local pid failed=0
 for pid in "${jobs_list[@]}";do wait "$pid" || failed=1; done
 jobs_list=()
 return "$failed"
}
trap 'echo "$(date -Is) queue exit=$?"' EXIT
jobs_list=()
echo "$(date -Is) wave 1: 7B GPU0-3, 1.5B GPU4-7"
launch q25_7b_inst 0
launch q25_15b_inst 4
finish_wave
echo "$(date -Is) wave 2: 0.5B GPU0-3"
launch q25_05b_inst 0
finish_wave
echo "$(date -Is) all workers finished"
