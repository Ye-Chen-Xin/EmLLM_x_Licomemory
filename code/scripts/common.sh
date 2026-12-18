set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
PY="$PWD/.envs/lico-core/bin/python"
CONFIG=${CONFIG:-configs/server.yaml}
CID=${CID:-c0}
PROFILE=${PROFILE:-q25_7b_inst}
ROOT=$("$PY" -c 'import sys,yaml;print(yaml.safe_load(open(sys.argv[1]))["output"])' "$CONFIG")
R="$ROOT/$CID"
SEG="$R/segment/$PROFILE"
run_stage() {
 local cmd=("$PY" -m lico_events "$@" --config "$CONFIG" --conversation "$CID" --resume)
 printf '%q ' "${cmd[@]}" >&2
 printf '\n' >&2
 "${cmd[@]}"
}
