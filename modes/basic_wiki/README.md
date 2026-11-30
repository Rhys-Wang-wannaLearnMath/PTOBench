# basic_wiki

Basic's single Pi Agent with the same four-step lifecycle, instructions,
combined Profile strategy, optimization objective, and PTOBench CLI. This Mode
adds only the read-only `pto_wiki/pypto_wiki` optimization reference and
registers no extra diagnostic tools or Unix sockets.

Use an independent local `.env` based on `.env.example`; credentials stay local
and are ignored by Git. Other backends are rejected in `preflight`.

Wiki snapshots are archived in `<session>/method/resources/pypto_wiki/`. A
separate ordinary-file copy at `<initial_workspace>/.mode_resources/pypto_wiki/`
is readable by `ptobench-agent` through existing Workspace mounts and protected
by Broker ownership and DAC. The prompt supplies its absolute `INDEX.md` path,
also usable from forked workspaces. `collect` verifies both copies against the
frozen manifest.
