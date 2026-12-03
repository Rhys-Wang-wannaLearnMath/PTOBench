# `modes/ptomni`

Lightweight, 100% self-contained single-session **Pi** optimization Mode for full-stack PTOBench (`opt`), replacing the legacy multi-agent host (archived at `modes/ptomni-v1`).

## Architecture

Instead of multi-role handoffs or multi-tool RPC overhead, `modes/ptomni` runs one continuous sandboxed Pi session paired with a frozen read-only `pypto_wiki` (including `04_simpler`) and a single deterministic Pi extension (`bridge/ptomni_guard.ts`) backed by a Broker-side Unix socket server (`guard_service.py`):

1. **0-Budget Pre-Evaluate Compile/Build Gate (`tool_call` on `bash`)**:
   Intercepts `ptobench evaluate` and `ptobench profile` when `candidate/` changed since the last verified hash, runs `ptobench-toolchain build <simpler|pypto-core>` (if C++ overlays changed) and `ptobench-toolchain compile` inside the unprivileged `ptobench-shell` child sandbox, and blocks broken code at `0` hardware-action cost.
2. **Automatic Post-Action Scoreboard & Profile Digest (`tool_result` on `bash`)**:
   - After `ptobench evaluate`: snapshots every new fastest passing `candidate/` into `method/ptomni/champion_candidate/` (`champion.json`), appends `[PTOmni Scoreboard]`, emits `[Stagnation Nudge]` after 3 consecutive Python-only tries with `< 2%` gain, and emits `[FINAL BUDGET = 1 WARNING]` when 1 hardware action remains and the current state trails Champion.
   - After `ptobench profile`: parses Combined Profile artifacts via self-contained `profile_digest.py` and appends a `<= 18`-line `[PTOmni Profile Digest]` (wall span vs AICore active vs AICPU/dispatch gap, bottleneck class, Cube/Vec/MTE PMU utilization, compiler hints/memory, and Top-3 slowest tasks).
3. **Champion Safety Net (`restore_champion` tool)**:
   Exposes one Pi tool `restore_champion({ workspace? })` to deterministically restore the fastest verified `candidate/` snapshot into a workspace before pivoting or spending the final hardware action.

## Self-Contained Layout

```text
modes/ptomni/
├── mode.yaml                # schema_version: 2, id: ptomni, profile_strategy: combined
├── .env.example             # Copy to gitignored .env for mode-local Pi provider config
├── instructions.md          # Full-Stack Progressive Dive optimization playbook
├── runner.py                # preflight / prepare / run / collect protocol entrypoint
├── prompt.py                # Concise full-stack task prompt builder
├── resources.py             # pypto_wiki freeze, SHA-256 verification, foreign-UID safe archive
├── profile_digest.py        # Self-contained Combined Profile -> <=18-line bottleneck digest
├── guard_service.py         # Broker Unix socket server (Scoreboard, Champion, Profile digest)
├── bridge/ptomni_guard.ts   # Pi extension (0-budget gate, tool_result middleware, restore_champion)
└── tests/                   # Unit, bridge, jiti, and sandbox alignment tests
```

Zero imports from any sibling Mode (`modes/basic*`, `modes/cannbot`, `modes/ptomni-v1`); uses only `modes/_shared` Pi configuration/recording helpers and public `evaluator` isolation APIs per `modes/PROTOCOL.md`.

## Verification

```bash
PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m pytest modes/ptomni/tests/ -q
PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m unittest evaluator/tests/test_all_modes_opt_alignment.py -v
```
