# basic_perfetto

Self-contained single Pi Agent Mode with two offline Perfetto tools
(`perfetto_query` and `render_swimlane`) and no optimization Wiki. It keeps
Basic's four-step lifecycle, `profile_strategy: combined`, and PTOBench CLI.

Use an independent local `.env` based on `.env.example`; credentials stay local
and are ignored by Git. Other backends are rejected in `preflight`.

Perfetto tool usage instructions (`knowledge/perfetto/SKILL.md` and its
references) are frozen into `<session>/method/resources/perfetto/` and exposed
read-only at `<initial_workspace>/.mode_resources/perfetto/SKILL.md` via Pi's
`--skill` flag. Pi image auto-resize is disabled in `settings.json` for raw PNG
inspection. No PyPTO optimization Wiki or Analyzer tools are included.

Pi's native extension (`agent/pi-tools/pi_perfetto.ts`) communicates with the
Mode Broker over `<session>/agent/perfetto.sock`. Tool calls are durably
audited under `method/perfetto_calls/` and registration is recorded in
`method/perfetto_registration.json`. `collect` finalizes unfinished calls,
removes the socket, verifies the frozen Perfetto guidance copy, and marks
collected archives read-only.
