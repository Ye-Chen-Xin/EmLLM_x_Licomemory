#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
# One independent process per visible GPU. Each job owns whole conversations.
IFS=, read -ra devices <<< "${GPUS:-0}"
pids=()
for i in "${!devices[@]}"; do
 (
  export CUDA_VISIBLE_DEVICES="${devices[i]}"
  for ((j=i;j<${COUNT:-10};j+=${#devices[@]})); do
   CID=c$j bash scripts/pilot.sh "$@"
  done
 ) &
 pids+=("$!")
done
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1;done
exit "$status"
