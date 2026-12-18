#!/usr/bin/env bash
set -eu
export LOCOMO344_MODEL=qwen HF_HUB_OFFLINE=1
d=artifacts/v3.4.4/locomo10_qwen
py=.envs/lico-core/bin/python
[[ ! -e $d && $# -gt 0 ]] || exit 2
bash scripts/locomo344.sh "$@" &
runner=$!
until [[ -e $d/profile.json ]]; do
    if ! kill -0 "$runner" 2>/dev/null; then wait "$runner"; exit 1; fi
    sleep 3
done
"$py" -u -m scripts.report_locomo344 --wait >"$d/validation.log" 2>&1 &
validator=$!
wait "$runner"
wait "$validator"
"$py" -m scripts.analyze_sm344
echo 0 > "$d/analysis_status"
