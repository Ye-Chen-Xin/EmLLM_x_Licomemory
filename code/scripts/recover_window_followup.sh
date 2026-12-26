#!/usr/bin/env bash
# Watch the already-running seven-group queue. Only retry connection and server failures.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
d=results/locomo345-445-v5-346-446-v6
exec 9>"$d/recovery.lock"
flock -n 9
exec >>"$d/recovery.log" 2>&1

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
transient_failure() {
    [[ "$(cat "$d/evaluate.exit")" == 1 ]] &&
        tail -n 1 "$d/evaluate.log" | grep -Eq '^RuntimeError: ChatECNU unavailable \((None|50[0234])\)$'
}
connected() {
    # No credentials, prompts or paid completions. Even HTTP 404 confirms a TLS connection.
    local code
    code=$(curl --silent --head --max-time 15 --output /dev/null --write-out '%{http_code}' \
        https://chat.ecnu.edu.cn/open/api/v1/models) || return 1
    [[ "$code" =~ ^(200|401|404|405)$ ]]
}

exec 8<"$d/evaluate.lock"
log "Watching the existing evaluation"
for attempt in 1 2 3; do
    flock -s 8
    if ! transient_failure; then
        log "Evaluation exit $(cat "$d/evaluate.exit"). No network retry."
        exit 0
    fi
    flock -u 8
    if [[ "$attempt" == 3 ]]; then log "Network retry limit reached"; exit 1; fi

    log "Waiting for ChatECNU connectivity before retry $attempt of 2"
    sleep "$((60 * attempt))"
    deadline=$((SECONDS + 3600))
    until connected; do
        if ((SECONDS >= deadline)); then log "Connection still unavailable"; exit 1; fi
        sleep 60
    done
    if ! transient_failure; then log "Queue state changed. Stopping."; exit 0; fi
    log "Resuming from the same checkpoints and credit ledger"
    # The launcher acquires its own exclusive lock and retains the original credit cap.
    bash scripts/run_window_followup.sh evaluate || log "Evaluation returned $?"
done
