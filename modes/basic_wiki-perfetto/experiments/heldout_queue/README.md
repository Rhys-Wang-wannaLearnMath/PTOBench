# Held-out Basic Wiki + Perfetto queue

This queue runs four selected held-out Cases under two matched Pi model
configurations. Each run has the same 100 accepted Profile/Evaluate hardware
action ceiling and one Finish verification action recorded in the available
Basic optimization Sessions; those runs consumed 50 and 74 actions. The Case,
seed Candidate, Provider, endpoint, API, and current `high` reasoning setting
stay matched between these arms; the GPT arm changes only `LLM_MODEL` and
declares image input for that model in Pi's temporary run configuration. The
historical Basic runs used `max` reasoning, so their speedups are selection
evidence rather than fully matched comparison arms.

The Case selection is limited by available evidence. Among the 12 current
held-out Cases, complete historical Basic optimization results exist for only
two: `deepseek_v4.decode_indexer_pro` (26.575x final speedup, 50 actions used
under a 100-action cap) and `deepseek_v4.decode_sparse_attn_flash` (2.339x,
74 actions used). These are the observed high and low cases. To reach two Cases
in each cohort, `deepseek_v4_flash_dspark.prefill_indexer_flash` is added as a
high-opportunity proxy (held-out static score 4.125/5), and
`deepseek_v4.moe_combine_flash` as a low-opportunity proxy (3.201/5). Both
proxies are stable single-device Cases, but they do not have a historical
Basic optimization outcome in the current workspace. Do not report them as
observed Basic winners or losers.

The GPT-6.1-Sol preflight used the Mode's configured Provider/endpoint and
`high` reasoning with a compact Perfetto PNG. Pi's native `read` delivered image
pixels, and the model identified four visible track labels and a time/activity
pattern. This preflight used no hardware actions. The GPT runs set Pi's model
metadata to `input: [text, image]` and `reasoning: true`, then restore the host
model catalog after the queue exits.

Run `./start_tmux.sh` from any directory. It starts the queue in the named
tmux session; the queue runs the eight YAMLs serially, restores the original
Mode `.env` and host Pi model catalog on normal exit or handled signals. Queue
logs and private savepoints are under
`/data2/ziruiwang/PTOBench/basic_wiki_perfetto_heldout_queue/`;
Session archives use the existing Agent-traversable roots under
`/data2/ziruiwang/PTOBench/stage5_trials/`.
