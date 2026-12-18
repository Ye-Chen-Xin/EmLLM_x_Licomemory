#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
run_stage replay --source "$R/source" --mode original --out "$R/E0/events" "$@"
run_stage replay --source "$R/source" --segments "$SEG/SM" --out "$R/$PROFILE/E1-M/events" "$@"
