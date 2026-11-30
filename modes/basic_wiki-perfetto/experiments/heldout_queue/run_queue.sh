#!/usr/bin/env bash
set -uo pipefail

REPO_ROOT="/data1/home/ziruiwang/pypto-lib/benchmarks/PTOBench"
MODE_ENV="$REPO_ROOT/modes/basic_wiki-perfetto/.env"
HOST_PI_MODELS="/data1/home/ziruiwang/.config/pypto-agent-provider/pi/models.json"
QUEUE_ROOT="/data2/ziruiwang/PTOBench/basic_wiki_perfetto_heldout_queue"
QUEUE_LOG="$QUEUE_ROOT/queue.log"
SESSION_RUNS_ROOT="/data2/ziruiwang/PTOBench/stage5_trials/runs"
CONFIG_DIR="$REPO_ROOT/modes/basic_wiki-perfetto/experiments/heldout_queue"

export PATH="/data1/home/ziruiwang/pypto-lib/.venv-official/bin:$PATH"
cd "$REPO_ROOT" || exit 2
mkdir -m 700 -p "$QUEUE_ROOT"
touch "$QUEUE_LOG"
chmod 600 "$QUEUE_LOG"
TMP_DIR="$(mktemp -d "$QUEUE_ROOT/.queue-savepoint.XXXXXX")" || exit 2
ENV_BACKUP="$TMP_DIR/mode.env"
MODELS_BACKUP="$TMP_DIR/pi-models.json"
cp -p "$MODE_ENV" "$ENV_BACKUP" || exit 2
cp -p "$HOST_PI_MODELS" "$MODELS_BACKUP" || exit 2

restore_configuration() {
    cp -p "$ENV_BACKUP" "$MODE_ENV"
    cp -p "$MODELS_BACKUP" "$HOST_PI_MODELS"
    rm -rf "$TMP_DIR"
}
trap restore_configuration EXIT
trap 'exit 130' INT TERM HUP

exec > >(tee -a "$QUEUE_LOG") 2>&1
printf 'queue_started_utc=%s\n' "$(date -u +%FT%TZ)"
printf 'repo=%s\n' "$REPO_ROOT"
printf 'run_root=%s\n' "$QUEUE_ROOT"
printf 'session_runs_root=%s\n' "$SESSION_RUNS_ROOT"
if ! python - "$SESSION_RUNS_ROOT" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd() / 'evaluator'))
import common
import session
session._validate_agent_traversal(Path(sys.argv[1]))
print('session_runs_root_agent_traversal=PASS')
PY
then
    printf 'session runs root is not Agent-traversable; no experiment started\n'
    exit 2
fi

write_model() {
    local model="$1"
    python - "$ENV_BACKUP" "$MODE_ENV" "$model" <<'PY'
from pathlib import Path
import re
import sys

source, target = map(Path, sys.argv[1:3])
model = sys.argv[3]
text = source.read_text()
updated, count = re.subn(r'(?m)^LLM_MODEL=.*$', f'LLM_MODEL={model}', text)
if count != 1:
    raise SystemExit('expected exactly one LLM_MODEL assignment in the saved Mode .env')
target.write_text(updated)
target.chmod(source.stat().st_mode & 0o777)
PY
}

enable_gpt_image_input() {
    python - "$MODELS_BACKUP" "$HOST_PI_MODELS" <<'PY'
import json
from pathlib import Path
import sys

source, target = map(Path, sys.argv[1:3])
data = json.loads(source.read_text())
matches = []
for provider in data.get('providers', {}).values():
    for model in provider.get('models', []):
        if model.get('id') == 'gpt-6.1-sol':
            model['input'] = ['text', 'image']
            model['reasoning'] = True
            matches.append(model)
if len(matches) != 1:
    raise SystemExit('expected exactly one registered gpt-6.1-sol model')
target.write_text(json.dumps(data, indent=2) + '\n')
target.chmod(source.stat().st_mode & 0o777)
print('gpt_model_input=text,image reasoning=true')
PY
}

run_case() {
    local model="$1"
    local config="$2"
    local label="$(basename "$config" .yaml)"
    if ! write_model "$model"; then
        printf 'model_config_failed model=%s config=%s\n' "$model" "$config"
        FAILURES=$((FAILURES + 1))
        return
    fi
    printf '\nrun_started_utc=%s model=%s config=%s\n' "$(date -u +%FT%TZ)" "$model" "$config"
    "$REPO_ROOT/pto-launcher" run "$config"
    local result=$?
    printf 'run_finished_utc=%s model=%s config=%s exit=%s\n' "$(date -u +%FT%TZ)" "$model" "$label" "$result"
    if [[ $result -ne 0 ]]; then
        FAILURES=$((FAILURES + 1))
    fi
}

FAILURES=0
if ! enable_gpt_image_input; then
    printf 'cannot enable image input in the registered gpt-6.1-sol model config\n'
    exit 2
fi

# Matched pairs are adjacent; reverse order for every other Case to reduce
# systematic order effects while keeping device work strictly serial.
run_case deepseek-flash "$CONFIG_DIR/01_decode_indexer_deepseek.yaml"
run_case gpt-6.1-sol "$CONFIG_DIR/02_decode_indexer_gpt.yaml"
run_case gpt-6.1-sol "$CONFIG_DIR/03_decode_sparse_attn_gpt.yaml"
run_case deepseek-flash "$CONFIG_DIR/04_decode_sparse_attn_deepseek.yaml"
run_case deepseek-flash "$CONFIG_DIR/05_dspark_prefill_indexer_deepseek.yaml"
run_case gpt-6.1-sol "$CONFIG_DIR/06_dspark_prefill_indexer_gpt.yaml"
run_case gpt-6.1-sol "$CONFIG_DIR/07_moe_combine_gpt.yaml"
run_case deepseek-flash "$CONFIG_DIR/08_moe_combine_deepseek.yaml"

printf '\nqueue_finished_utc=%s failures=%s\n' "$(date -u +%FT%TZ)" "$FAILURES"
exit "$FAILURES"
