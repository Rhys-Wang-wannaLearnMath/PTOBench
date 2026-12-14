# Two-Stage Fresh-Context Relay

`two-stage` runs up to two independent native Pi sessions in one PTOBench Session. Round 1 uses the Basic prompt and tool surface. When it exits successfully with hardware budget remaining and exploration open, the host forks a registered workspace, restores the best valid Round 1 candidate (or the clean starting candidate), and starts Round 2 with no inherited conversation history. Both rounds share the Session action ledger; the Launcher performs its normal final verification.

An optional `method_options.seed_round1_run` points to a completed Basic Session. Preflight validates its Case, closure, remaining hardware budget, and candidate source. The run then mirrors prior `.benchmark_outputs/` read-only, forks a fresh workspace, restores the seed candidate, and runs only Round 2. `total_hardware_budget` optionally supplies the original total used to calculate the seed's remaining budget.

The method archives per-round logs and native transcripts under `method/round_1/` and `method/round_2/`, with `method/relay_summary.json` containing action, latency, token, and seed provenance data. Round 2 prompts use the actual forked workspace name and list the available Round 1 output paths.

Run its tests with:

```sh
PYTHONPATH=.:evaluator:evaluator/tests python -m pytest modes/two-stage/tests/test_two_stage.py -v
```
