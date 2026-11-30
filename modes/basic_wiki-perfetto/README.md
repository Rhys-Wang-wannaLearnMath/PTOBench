# basic_wiki-perfetto

An experimental, self-contained Pi Mode for offline PyPTO Trace Processor analysis.
It keeps Basic's four-step lifecycle, combined Profile strategy, and frozen Wiki.
It registers exactly two Mode-private read-only tools: `render_swimlane` and
`perfetto_query`; both use a Session-local Unix socket and durable call records.

Use an independent local `.env` based on `.env.example`; credentials stay local and
are ignored by Git. The effective Pi Provider, model, and reasoning are resolved by
the existing preflight and recording helpers. Other backends are rejected.

Wiki snapshots are archived in `<session>/method/resources/pypto_wiki/`. A separate
ordinary-file copy at `<initial_workspace>/.mode_resources/pypto_wiki/` is readable
through the existing Workspace mounts. Collection checks both copies against the
frozen manifest.

Perfetto workflows are frozen under `<session>/method/resources/perfetto/` and
readable at `<initial_workspace>/.mode_resources/perfetto/SKILL.md`. The Mode uses
the pinned local Trace Processor, Chip-schema PyPTO converter, official Perfetto UI,
Playwright and Chromium recorded in `reports/prerequisites.md` and
`reports/perfetto_ui_runtime.json`. It fails closed if any pinned runtime is missing.
Trace Processor runs without network access and sees only its selected converted
trace plus disposable scratch space. The headless browser runs in a separate network-
isolated Bubblewrap namespace, serves the official UI from the local cache, and reads
the exact converted trace in read-only mode. The UI and Trace Processor are separate
parsers; both tool results include the converted Trace SHA-256, Profile event ID and
scope so their evidence can be reconciled. The Trace Processor cache is reused across
queries, and screenshots are written with metadata sidecars into the Agent workspace.
Use `render_swimlane` for an overview or absolute `start_ns`/`end_ns` SQL time window,
optionally expand named tracks or add a validated SQL Debug Slice Track. For an exact
lane view, query `track_id` and pass its decimal value in `track_ids`; a highlight query
that returns `track_id` selects those tracks automatically. The result and sidecar map
SQL IDs to UI track IDs/URIs and report expansion and viewport visibility. Use IDs to
disambiguate duplicate names. Focused, dense views can request `viewport_width: 1920`
and `viewport_height: 1080`; the default
remains 1280×720. Then inspect the PNG with Pi's native `read`. Range metadata records the request separately from
the displayed viewport. The renderer reads the visible range using Perfetto's built-in
“Copy selected time window to clipboard” command in the UI command palette; if that
readback fails, it marks the displayed range unavailable. UI clamping can include
padding beyond the trace bounds, so rely on the returned range. Workspace-rendered PNG
and sidecar files are capped at 128 files or 64 MiB; reaching either cap blocks new
renders without deleting existing images.

Run the offline suite with `pytest -q modes/basic_wiki-perfetto/tests`. The
three randomized synthetic-image native-`read` probes passed; see
`reports/visual_smoke/task3_image_capability.json`. The archived Profile also
produced official Perfetto overview and zoom screenshots. Pi's native `read`
inspected the zoom image under the Mode's configured Provider/model. Its image
hash and visible-track summary are recorded in
`reports/acceptance/archived_profile/pi_read.json` and the integrated acceptance
record. A follow-up real-Case check of the compact 1280×720 viewport, including
Pi's focused SQL-highlight feedback and the one-action Session limitation, is
recorded in
[`reports/acceptance/stage2/compact_viewport_live_check.md`](reports/acceptance/stage2/compact_viewport_live_check.md).
The requested UI range remains distinct from the read-back displayed range. See
`reports/readiness.md` for the current acceptance state.
