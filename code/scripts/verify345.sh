#!/usr/bin/env bash
set -eu
export LOCOMO345=1 LOCOMO344_MODEL="$1"
d=artifacts/v3.4.5/locomo10
if [[ $1 == qwen ]]; then d=${d}_qwen; fi
py=.envs/lico-core/bin/python
cp scripts/{verify345.sh,report_locomo344.py,analyze_sm344.py,sm_direction.py,compare345.py} "$d/snapshot/scripts/"
"$py" -u -m scripts.report_locomo344 --wait
"$py" -m scripts.analyze_sm344
"$py" -m scripts.compare345
echo 0 > "$d/analysis_status"
