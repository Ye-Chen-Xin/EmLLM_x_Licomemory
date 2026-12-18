#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
run_stage report --runs "$R/E0" "$R/$PROFILE/E1-M" --out "$R/$PROFILE/report" "$@"
