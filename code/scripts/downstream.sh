#!/usr/bin/env bash
# Run LiCoMemory on message-refined SM cuts. Use the same naming as the viewer.
source "$(dirname "$0")/common.sh"
paired=false
if [[ ${1:-} == --paired ]]; then
    paired=true
    shift
fi
action=run
if [[ ${1:-} == --events-only || ${1:-} == --report-only ]]; then
    action=$1
    shift
fi
dry=false
for arg in "$@"; do
    if [[ $arg == --dry-run ]]; then dry=true; fi
done
post_args=("$PY" -m scripts.postprocess_messages --config "$CONFIG" --conversation "$CID" --resume)
settings=$("$PY" - "$CONFIG" "$PROFILE" <<'PY'
import sys, yaml
from pathlib import Path
from scripts.postprocess_messages import MODELS, group_name
cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
root = Path(cfg["output"])
model = next((k for k, v in MODELS.items() if v == sys.argv[2]), None)
if not model:
    raise SystemExit(f"Unsupported postprocessing profile: {sys.argv[2]}")
post = cfg.get("postprocess", {})
name = group_name(post.get("method", "v1"), post.get("window_size", 0))
# Same version/group layout as scripts.postprocess_messages.
parent = next((p for p in root.parents if p.name == "artifacts"), root.parent)
version = root.relative_to(parent)
top, *group = version.parts
ranking = cfg["memory"].get("ranking", "weighted")
if ranking not in ("paper", "weighted", "upstream_with_valid_provenance"):
    raise SystemExit("Unknown memory.ranking")
print(model, parent, version, parent.joinpath(top, "post-" + name, *group), ranking)
PY
)
read -r model parent version post_root ranking <<< "$settings"
post_args+=(--root "$parent" --version "$version" --model "$model")
post="$post_root/$CID"
group="$post/$PROFILE/licomemory"
groups=("$group")
facts="$R/facts"
report=report
if "$paired"; then
    groups=("$R/E0" "$group")
    report=paired-report
fi
suffix=""
if [[ $ranking == paper ]]; then suffix="-paper"; fi
if [[ $action != --report-only ]]; then
    run_stage prepare "$@"
    if "$dry"; then
        printf '%q ' "${post_args[@]}"
        printf '\n'
    else
        "${post_args[@]}"
    fi
    run_stage replay --source "$R/source" --segments "$post/segment/$PROFILE/SM" --out "$group/events" "$@"
    if "$paired"; then
        run_stage replay --source "$R/source" --mode original --out "$R/E0/events" "$@"
    fi
    for target in "${groups[@]}"; do
        if [[ $action != --events-only ]]; then
            run_stage summarize --events "$target/events" --source "$R/source" --out "$target/summaries" "$@"
        fi
        run_stage chunk --source "$R/source" --events "$target/events" --out "$target/chunks" "$@"
        if [[ $action == --events-only ]]; then continue; fi
        run_stage extract --chunks "$target/chunks" --out "$facts" "$@"
        run_stage build --source "$R/source" --events "$target/events" --chunks "$target/chunks" --facts "$facts" --summaries "$target/summaries" --out "$target/graph" "$@"
        run_stage query --graph "$target/graph" --questions "$R/questions" --out "$target/answers$suffix" "$@"
        run_stage judge --answers "$target/answers$suffix" --gold "$R/gold" --out "$target/judge$suffix" "$@"
    done
    if [[ $action == --events-only ]]; then exit 0; fi
fi
runs=()
for target in "${groups[@]}"; do
    runs+=("$target/judge$suffix")
done
run_stage report --facts "$facts" --runs "${runs[@]}" --out "$group/$report$suffix" "$@"
