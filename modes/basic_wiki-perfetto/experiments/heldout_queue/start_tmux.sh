#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/data1/home/ziruiwang/pypto-lib/benchmarks/PTOBench"
SESSION="basic_wiki_perfetto_heldout_20261120"
SCRIPT="$REPO_ROOT/modes/basic_wiki-perfetto/experiments/heldout_queue/run_queue.sh"

if tmux has-session -t "$SESSION" 2>/dev/null; then
    printf 'tmux session already exists: %s\n' "$SESSION" >&2
    exit 1
fi
tmux new-session -d -s "$SESSION" -c "$REPO_ROOT" "$SCRIPT"
printf 'started tmux session: %s\n' "$SESSION"
printf 'attach: tmux attach -t %s\n' "$SESSION"
