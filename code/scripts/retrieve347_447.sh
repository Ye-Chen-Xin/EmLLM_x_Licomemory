#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
ulimit -c 0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=results/locomo347-447/downstream
exec 7>"$d/retrieve.lock"
flock 7
exec >>"$d/retrieve.log" 2>&1
trap 'echo "$?" > "$d/retrieve.exit"' EXIT
echo running > "$d/retrieve.exit"
# If a direct offline invocation is already producing results, let it finish first.
if [[ -n "${1:-}" ]]; then
    [[ $1 =~ ^[0-9]+$ ]] || exit 2
    while grep -aq 'scripts.eventlens_retrieve' "/proc/$1/cmdline" 2>/dev/null; do sleep 5; done
fi
.envs/lico-core/bin/python -B - <<'PY' && exit 0
import json
from scripts.eventlens_graphs import RUN, ROOTS, target, q
report = RUN / 'retrieval.json'
if not report.exists():
    raise SystemExit(1)
counts = json.loads(report.read_bytes())
complete = all(
    counts.get(k,{}).get("done") == 1986
    and all((target(root,cid) / "retrieval-ecnu-max/_SUCCESS").is_file()
            for cid in q.CONVERSATIONS)
    for k,root in ROOTS.items()
)
raise SystemExit(0 if complete else 1)
PY
.envs/lico-core/bin/python -B -u -m scripts.eventlens_retrieve
