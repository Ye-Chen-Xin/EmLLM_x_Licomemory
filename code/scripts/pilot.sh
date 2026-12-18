#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
run_stage prepare "$@"
run_stage segment --profile "$PROFILE" --modes S SM SC "$@"
bash scripts/replay_only.sh "$@"
