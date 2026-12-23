#!/usr/bin/env bash
exec bash "$(dirname "$0")/downstream.sh" --paired --report-only "$@"
