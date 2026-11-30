# basic_tool

Basic's single Pi Agent with the same four-step lifecycle, instructions,
combined Profile strategy, optimization objective, and PTOBench CLI. This Mode
adds only the nine read-only PTOAnalyzer tools and does not inject the
optimization Wiki or Perfetto tools.

The runtime in `pto_analyzer/` is a byte-identical frozen copy pinned in
`analyzer_manifest.json`. All selection, transport, and auditing live outside
that copy. Runtime execution does not import `modes/ptomni/pto_analyzer` or
`modes/basic_wiki-tool`.

Use an independent local `.env` based on `.env.example`; credentials stay local
and are ignored by Git. Other backends are rejected in `preflight`.

Pi's native extension (`agent/pi-tools/pi_analyzer.ts`) talks to the Python
Broker over the current Session's `agent/analyzer.sock`. Each invocation is
audited under `method/analyzer_calls/` and tool visibility is recorded in
`method/analyzer_registration.json`. `collect` finalizes any unfinished calls
as `interrupted`, removes the socket, and freezes archives read-only.
