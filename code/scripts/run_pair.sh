#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
run_stage extract --source "$R/source" --out "$R/facts" "$@"
for group in "$R/E0" "$R/$PROFILE/E1-M";do
 run_stage summarize --events "$group/events" --out "$group/summaries" "$@"
 run_stage build --source "$R/source" --events "$group/events" --facts "$R/facts" --summaries "$group/summaries" --out "$group/graph" "$@"
 run_stage query --graph "$group/graph" --questions "$R/questions" --out "$group/answers" "$@"
 run_stage judge --answers "$group/answers" --gold "$R/gold" --out "$group/judge" "$@"
done
bash scripts/report.sh "$@"
