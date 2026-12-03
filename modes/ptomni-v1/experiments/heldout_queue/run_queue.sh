#!/usr/bin/env bash
set -uo pipefail

REPO_ROOT="/data1/home/ziruiwang/pypto-lib/benchmarks/PTOBench"
QUEUE_ROOT="/data2/ziruiwang/PTOBench/ptomni_heldout_extremes_percase100_20261126_restart3_wiki_shared"
QUEUE_LOG="$QUEUE_ROOT/queue.log"
CONFIG_DIR="$REPO_ROOT/modes/ptomni-v1/experiments/heldout_queue"

export PATH="/data1/home/ziruiwang/pypto-lib/.venv-official/bin:$PATH"
cd "$REPO_ROOT" || exit 2
mkdir -m 700 -p "$QUEUE_ROOT"
exec > >(tee -a "$QUEUE_LOG") 2>&1
printf 'queue_started_utc=%s\n' "$(date -u +%FT%TZ)"
printf 'queue_root=%s\n' "$QUEUE_ROOT"

failures=0
for config in "$CONFIG_DIR"/*.yaml; do
    printf 'START %s\n' "$(basename "$config")"
    "$REPO_ROOT/pto-launcher" run "$config"
    status=$?
    printf 'DONE config=%s exit=%s\n' "$(basename "$config")" "$status"
    if [[ $status -ne 0 ]]; then
        failures=$((failures + 1))
    fi
done

printf 'queue_finished_utc=%s failures=%s\n' "$(date -u +%FT%TZ)" "$failures"
exit "$failures"
