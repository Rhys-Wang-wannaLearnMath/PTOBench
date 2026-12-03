# PTOmni controlled-session acceptance

## Status

Hardware acceptance remains incomplete. The first controlled run reached its
six-action budget without a final result. Session
`20261125T161818Z_4b1919842605` used zero hardware actions and exited without a
result after its Lead plan was rejected for invalid mechanism names. Session
`20261125T171941Z_a6966af998ee` also used zero hardware actions: the selected
GLM model had no available provider channel. The operator then updated the
mode-local `.env` to select DeepSeek; keep that file and its credentials local.

Session `20261125T172257Z_1919e49abae1` used the DeepSeek profile and completed
the parent combined Profile. Compute made five compile-failing Evaluate calls,
then two Candidates passed correctness at 38.46 μs and 32.64 μs. Dataflow's
first Evaluate failed compilation. The nine-action budget was exhausted while
Dataflow was running; Schedule, Assembler, Curator, and Finish did not complete.
This is not a complete acceptance result.

The next DeepSeek run, `20261125T180256Z_0b26ad6afb54`, completed its Parent
Profile and reached all tuner, Assembler, Challenger, and Curator stages. It
used 15 of 20 hardware actions; seven Evaluate actions passed correctness, and
the best observed clean Evaluate measured 19.1 μs (14.002x against the
reference). The Assembler decision remained incomplete, the RunState remained
in `curating`, and no Finish or `final_result.json` was committed. Launcher
reported `infrastructure_error`; this run therefore does not establish full
hardware acceptance. Its Agent and NPU processes had exited at inspection.

The active local configuration is `deepseek-flash-max`; the effective model and
reasoning are resolved through the mode-local `.env`. Do not put credentials in
this file or Session records.

## Fixed run configuration

Use the one-card Case `qwen3_14b.topk_select_k1`, which uses the repository's
`a2a3_single_card` environment and its configured device. Keep the existing
Case, seed, comparator, environment, and active Pi profile unchanged. Use the
following finite budget for the next run: one Parent combined Profile plus at
most nineteen team Evaluate/Profile actions; PTOBench Finish remains one
separately accounted action.

```yaml
case: qwen3_14b.topk_select_k1
mode: ptomni
optimizer:
  id: ptomni_acceptance_20261126_retry01
  backend: pi
  profile: deepseek-flash-max
output:
  runs_root: /data1/home/ziruiwang/pypto-lib/benchmarks/PTOBench/runs
  snapshots_root: /data1/home/ziruiwang/pypto-lib/benchmarks/PTOBench/snapshots
budget:
  max_hardware_actions: 20
  finish_actions: 1
```

Save it outside protected Case and mode trees as
`/tmp/ptomni_acceptance_20261126_retry01.yaml`. Before starting, confirm the Case's
configured device is idle, required Pi authentication is available through the existing local
configuration, and the output roots are traversable by `ptobench-agent`.

Run with the Case venv so preflight can import the locked PyPTO package:

```bash
/data1/home/ziruiwang/pypto-lib/.venv-official/bin/python \
  pto-launcher run /tmp/ptomni_acceptance_20261126_retry01.yaml
```

## Acceptance checks

1. Verify the first optimization Round orders Lead, Parent combined Profile,
   Compute, Dataflow, Schedule, Assembler, and Curator. Confirm all three
   Tuners start from the exact Parent Profile Event and run serially. Each
   Tuner may Profile its own assigned Candidate as needed; verify the new
   Profile Event is recorded and becomes the source for its subsequent
   PTOAnalyzer calls.
2. Verify Assembler either selects a passing existing Candidate or makes a
   composition Candidate that passes a new PTOBench Evaluate. No Candidate
   without a passing Evaluate may become the next Parent.
3. Verify Curator closes the Round with a source-linked Case Memory entry;
   inspect any Challenger invocation against its recorded trigger.
4. Reconstruct the actions and final choice from `events.jsonl`,
   `protection/manifest.json`, `method_collection.json`,
   `method/ptomni/rounds/`, `method/ptomni/CASE_MEMORY.md`, Analyzer call
   records, and `launcher_result.json`. Check that the Agent process group and
   Unix sockets are gone after Launcher completion.
5. Record elapsed time and the PTOBench action count as one engineering
   acceptance only; do not infer performance benefit from this single run.

## Verification record

- PTOmni CPU tests: `150 passed` on 2026-11-26 using the locked Python after
  restricting Lead mechanism names to the contract vocabulary.
- Read-only PTOmni Launcher preflight: passed for the fixed Case and DeepSeek
  profile, resolving to `deepseek-flash` with `high` reasoning.
- Focused runtime-copy and Pi mount tests: passed. A separate unrelated
  independent-method Launcher test failed because its temporary output root
  was not traversable by `ptobench-agent` in this host environment.
- Full selected Launcher/isolation regression: not clean. It reported
  23 failures and 80 passes in the locked-Python run; most Launcher failures
  came from temporary test output roots that do not satisfy the current
  preconfigured Agent-traversal requirement. One isolated Pi test also found a
  writable-context expectation mismatch. These failures were not changed as
  part of the PTOmni audit.
- `git diff --check`: passed after the prompt and test update on 2026-11-26.
- Real hardware acceptance: incomplete; see Status above.
- Latest controlled hardware run: 15/20 hardware actions used; seven Evaluate
  passes, best observed clean Evaluate 19.1 μs / 14.002x; no committed Finish.
  The round did not close after Curator, so the result remains incomplete.
