# PTOmni

PTOmni is a sequential, recoverable Agent team for PyPTO optimization. The
method entry point follows the PTOBench `preflight / prepare / run / collect`
protocol; its business logic lives in this directory.

Each Round asks Lead for a validated plan, profiles the Parent Candidate once
with a combined Profile, then runs the selected Tuners serially from independent
forks. Every selected Tuner can request a combined Profile of its own assigned
Candidate whenever it needs fresh performance evidence; this capability is not
gated by the Lead plan. Each Profile is recorded by PTOBench and counts against
the existing Session-wide hardware-action budget. After a Tuner Profiles, its
next PTOAnalyzer call uses that new Profile. Assembler chooses a passing
Candidate or requests a fresh composition workspace whose Candidate must pass
PTOBench Evaluate. Curator updates the Run's `CASE_MEMORY.md` before the Round
closes; Challenger runs only when a review trigger or evidence conflict exists.
PTOBench Events remain authoritative for Candidate identity, correctness,
latency, Profile results, and action budgets.

`host.py` owns the Round flow; `runner_adapter.py` uses only the public
`ptobench fork/profile/evaluate` CLI; `records.py` stores recoverable Round
records and references to PTOBench Events. Wiki reads are bounded and frozen
for the Session. Analyzer calls use the existing implementation in
`pto_analyzer/` and bind to the exact combined Profile Event. The Pi bridge and
role sessions are mode-local.

Role checks in the Host are an auditable workflow policy. They do not provide
strong filesystem isolation between workspaces in a shared Agent shell. A
direct unauthorized CLI action can be detected and recorded after the fact;
PTOBench remains responsible for enforcing Session-wide workspace and action
budgets.

The PTOmni integration does not add a PTOBench public mode branch, a second
Analyzer implementation, or a second hardware-action ledger. The existing
PTOBench public runtime and CLI remain responsible for isolation, execution,
and final results.

Run the CPU suite with the repository's locked Python:

```bash
/data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m pytest -q modes/ptomni/tests
```

The controlled real-session acceptance configuration and current hardware
readiness are recorded in [acceptance.md](acceptance.md).
