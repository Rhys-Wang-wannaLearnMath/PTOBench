# `basic_wiki-perfetto` Task Checklist

Follow [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md). Keep changes inside `modes/basic_wiki-perfetto/`. The accepted visualizer is the official Perfetto UI controlled by headless Playwright; the earlier custom Python PNG renderer is not on the accepted path.

## Existing evidence (already completed)

- [x] The PyPTO converter, archived combined Profile artifact contract, pinned Trace Processor v59.1, persistent query session, and offline confinement were inspected and recorded in [`planning/perfetto_skill_audit.md`](../planning/perfetto_skill_audit.md) and [`reports/prerequisites.md`](../reports/prerequisites.md).
- [x] An earlier offline-query record captured 35 passing tests, successful conversion/query against one archived Profile, archive immutability, and zero Profile/Evaluate/NPU actions: [`reports/offline_trace_query.json`](../reports/offline_trace_query.json). Current verification is recorded in [`reports/readiness.md`](../reports/readiness.md).
- [x] Three randomized synthetic PNGs were read through the current Pi configuration and their marker/lane checks passed: [`reports/visual_smoke/task3_image_capability.json`](../reports/visual_smoke/task3_image_capability.json). This synthetic evidence alone does not verify actual Perfetto UI image reading; that is recorded separately under Phase 3.
- [x] The earlier Python timeline-rendering approach was replaced on the accepted path by official Perfetto UI + Playwright; it is not counted as final renderer acceptance.

## Phase 1 — Official UI runtime and tool contract

- [x] **Task 1:** Pin a locally served official Perfetto UI build plus Playwright/Chromium. Verify trace loading, embedding, range control, track commands, screenshot behavior, optional SQL Debug Slice Track, offline operation, hashes, and attribution as described in `IMPLEMENTATION_PLAN.md`.
- [x] **Checkpoint 1:** A synthetic Trace loads in headless Chromium and produces a Perfetto UI PNG from a loopback-served page, with external network disabled.
- [x] **Task 2:** Reconcile the manifest, specs, dispatch, bridge, tests, and prompt to exactly `perfetto_query` and `render_swimlane`. Resolve the current `inspect_slice` mismatch without adding a third tool.
- [x] **Checkpoint 2:** Pi's registered tool extension reports exactly those two tools; the registration smoke test confirms the Broker receives the registration.

## Phase 2 — Official UI rendering and PerfettoSQL linkage

- [x] **Task 3:** Replace the hand-drawn Python PNG renderer with official Perfetto UI + Playwright capture. Load the selected converted Trace and write the screenshot into the Agent-readable workspace.
- [x] **Task 4:** Overview, SQL-selected zoom, track selection, and bounded SQL Debug Slice Track are implemented. The renderer reads the actual visible window through Perfetto's built-in command palette command; tests cover an exact in-range request and the pinned UI's padded out-of-range behavior.
- [x] **Task 5:** Update the local Perfetto AI Skill adaptation, PyPTO workflow, Mode instructions, and prompt. They describe the two-tool loop, shared Trace hash, time-unit conversion, Pi `read`, evidence limits, and optional Debug Track.
- [x] **Task 6:** Add focused checks for read-only SQL/highlight validation, trace identity, nonzero timestamp origins, window conversion, local-only browser traffic, and browser/Trace Processor cleanup.

### Checkpoint 3 — Offline implementation

- [x] The UI screenshot response and sidecar identify the selected Profile, scope, and SHA-256 of the immutable converted Trace.
- [x] A supplied timestamp range is converted from SQL nanoseconds to the official UI's absolute seconds and recorded as a UI range request; rendering reuses the already converted Trace and makes no Profile or Evaluate call.
- [x] The actual displayed UI range is read back from Perfetto's UI command. An out-of-range synthetic request confirms v59.1 returns a 1% padded viewport (1.98–4.02 s for a 1–5 s request over a 2–4 s trace), not the trace bounds themselves.
- [x] PNG and metadata are written to the Agent workspace; the source Profile archive remains read-only.
- [x] Unsupported tracks and out-of-range windows are reported or rejected; the Agent guidance avoids inventing causal explanations for missing instrumentation.

## Phase 3 — Existing-Profile acceptance

- [x] **Task 7 pipeline:** Run the focused CPU suite, synthetic UI cases, and one existing archived combined Profile through conversion, SQL query, UI overview/zoom, and PNG output. Evidence is in [`reports/acceptance/archived_profile/evidence.json`](../reports/acceptance/archived_profile/evidence.json).
- [x] **Task 7 image read:** Pi's native `read` inspected the actual archived Perfetto UI screenshot under the current Mode Provider/model configuration. The image hash and observed track/layout summary are recorded in [`reports/acceptance/archived_profile/pi_read.json`](../reports/acceptance/archived_profile/pi_read.json).
- [x] Record Profile event ID, trace hash, SQL/range/image evidence, tool registration/call records, archive immutability, cleanup, and Profile/Evaluate/NPU action counts. The latest evidence records the actual screenshot interpretation as passed; the earlier no-key attempt remains historical.
- [x] **Task 8 report:** Freeze the offline readiness report and record the Mode boundary, exactly two tools, docs, focused tests, and unresolved limitation in [`reports/readiness.md`](../reports/readiness.md).

### Checkpoint 4 — Offline readiness

- [x] Tasks 1–8 have acceptance evidence, including requested-versus-displayed viewport readback. The offline checks and actual screenshot read are reproducible from [`reports/readiness.md`](../reports/readiness.md).
- [x] No device-backed work began before approval; the approved Task 9 Sessions and their hardware actions are recorded in [`reports/acceptance/task9_pilot.md`](../reports/acceptance/task9_pilot.md).

## Pause before device-backed work

- [x] Before the approved NPU/device-backed work, reported the Case, Profile, Candidate, commands, Session configuration, expected action counts, and why the existing archived Profile was insufficient: [`reports/readiness.md`](../reports/readiness.md).
- [x] Waited for and received explicit user approval before launching either Session.

## Phase 4 — Optional approved real-Agent pilot

- [x] **Task 9:** Ran the matched Basic vs. `basic_wiki-perfetto` single-Case pilot after explicit approval; evidence: [`reports/acceptance/task9_pilot.md`](../reports/acceptance/task9_pilot.md).
- [x] Recorded tool registration and calls, image reads, Candidate/evaluation outcomes, Session identities, actions, tokens/time, and limitations. The treatment registered both tools but chose not to call them or read a trace image.
- [x] Labeled the result as a feasibility check, not a general performance claim.

## Final checkpoint

- [x] Exactly two custom tools are active and their schemas, Broker routing, prompt, and tests agree.
- [x] `perfetto_query` is bounded; the renderer uses the pinned official Perfetto UI and headless Playwright.
- [x] SQL results and screenshots trace back to the same validated Profile/scope/converted-Trace hash.
- [x] The current model inspected the actual generated Perfetto UI PNG through Pi `read`; the read record is [`reports/acceptance/archived_profile/pi_read.json`](../reports/acceptance/archived_profile/pi_read.json).
- [x] This implementation changed no PTOBench public/shared code, PTOAnalyzer, or other Mode; pre-existing workspace changes outside this Mode were left untouched.
- [x] The device-backed pilot started only after explicit approval and stayed within both Sessions' action budgets.
