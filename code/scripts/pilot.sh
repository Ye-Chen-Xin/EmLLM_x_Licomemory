#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
run_stage prepare "$@"
run_stage segment --profile "$PROFILE" "$@"
bash scripts/replay_only.sh "$@"
