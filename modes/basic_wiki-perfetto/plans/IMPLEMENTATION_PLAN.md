# Implementation Plan: `basic_wiki-perfetto`

Updated 2026-11-20 to use Perfetto's own UI for screenshots and connect it to the PerfettoSQL workflow.

## Goal

Build an experimental, self-contained PTOBench Mode modeled on `modes/basic_wiki-tool`. The Agent can query a completed PyPTO Profile and ask for an overview or focused screenshot of its swimlane timeline. Both operations use the same verified Profile and the same converted Trace artifact.

The target has exactly two Mode-private Agent tools:

1. `perfetto_query` runs bounded PerfettoSQL against the Mode's local Trace Processor session.
2. `render_swimlane` opens the same converted Trace in the official Perfetto UI, sets an overview or time window, and uses headless Playwright to save a PNG that Pi's native `read` can inspect.

Perfetto AI Skill is the Agent-facing analysis guide, not another Agent, Python package, or registered tool. Its useful query and workflow practices are adapted into Mode-local PyPTO guidance and routed to `perfetto_query` and `render_swimlane`.

## Scope and boundaries

- Keep this implementation inside `modes/basic_wiki-perfetto/`. Do not change PTOBench public/shared code, `modes/ptomni/pto_analyzer`, `modes/basic_wiki-tool`, or other Modes.
- Reuse Basic's Mode lifecycle, combined Profile strategy, Wiki snapshot, Pi extension/Broker transport, and durable tool-call records.
- Use the official PyPTO swimlane converter and an integrity-verified completed combined Profile. Tools only read Profile artifacts; rendering and SQL never start `profile`, `evaluate`, or an optimization run.
- Use the official Perfetto UI with a pinned, locally served UI build and pinned headless Chromium/Playwright. A Mode Session must not download binaries or contact a public trace viewer. Do not upload the trace.
- Keep the converted Trace file read-only. The UI and the local Trace Processor may have separate in-memory databases; consistency is established by loading the exact same converted Trace bytes and recording its SHA-256, Profile event ID, and trace scope in both tool results. Do not claim that they share one in-memory database.
- Save screenshots and a small metadata sidecar in the registered Agent workspace. The source Profile archive remains outside the Agent's ordinary workspace mount.
- Keep rank/dispatch scopes on separate clocks unless Profile metadata proves their timestamps share a clock.
- Do not use Python/Matplotlib or a custom drawing implementation for the final swimlane. Existing hand-drawn PNG code is a prototype to replace, not a fallback to keep silently.

## Current state and migration notes

Tasks 1–8 are implemented and their latest offline and archived-Profile evidence is in [`reports/readiness.md`](../reports/readiness.md). The accepted renderer uses the pinned official Perfetto UI and headless Playwright; the earlier custom drawing path is not used. Registration, manifest, Broker dispatch, Pi bridge, tests, and guidance agree on the two tools `perfetto_query` and `render_swimlane`.

The archived-Profile acceptance uses only existing data and records zero new Profile, Evaluate, or NPU actions. Pi's native `read` inspected the actual official UI screenshot under the Mode's configured Provider/model. The older `offline_trace_query.json` and `task3_blocker.json` remain historical records and do not describe current readiness.

Pinned UI v59.1 validation (2026-11-20) confirmed that the embedding API accepts `timeStart`/`timeEnd` and `viewPercentage` but does not expose a viewport readback. The built-in `CopyTimeWindow` command remains available through Perfetto's ordinary command palette. The headless adapter invokes it as a UI keyboard interaction, reads the local browser clipboard, and parses the command's `ts >= … and ts < …` result as the actual displayed nanosecond window. The three browser-based synthetic UI tests verify an in-range request and an out-of-range request; v59.1 displays 1.98–4.02 s for a request of 1–5 s over a 2–4 s trace. This records its 1% viewport padding rather than treating it as an exact clamp to trace bounds. If the command or clipboard readback is unavailable, the renderer keeps the screenshot and reports the actual window as unavailable.

## Architecture

```text
completed combined Profile
  └─ verified indexed PyPTO artifacts
      └─ official PyPTO swimlane converter
          └─ one immutable converted Chrome Trace JSON (content hash)
              ├─ local Perfetto Trace Processor ── perfetto_query
              └─ pinned local Perfetto UI in headless Chromium
                   └─ official UI controls + Playwright screenshot ── render_swimlane
                                                               └─ workspace PNG → Pi read
```

### Shared source and query-to-image loop

`perfetto_query` uses the already implemented pinned Trace Processor service. `render_swimlane` loads the exact Trace JSON produced for that Profile/scope into the official Perfetto UI. Each call returns the Profile ID, scope ID, converted-trace SHA-256, and the query or display parameters that identify its evidence. This provides a verifiable shared data source even though Trace Processor and Perfetto UI parse the trace in separate processes.

The Agent can query event timestamps, choose a time interval, and pass that interval to `render_swimlane`. Accept `start_ns` and `end_ns` in the same absolute timestamp coordinate used by PerfettoSQL `slice.ts`; convert to the UI API's documented time unit at the adapter boundary. The current official embedding guide describes `timeStart`/`timeEnd` in absolute trace seconds, not seconds relative to the trace start, and says out-of-range views are clamped. Never assume the trace starts at zero. The adapter uses `viewPercentage: 1` to zoom the requested interval to the viewport, then reads the actual window through the built-in Perfetto UI command palette. Return the displayed range read from the UI, including any padding; if that command or its clipboard is unavailable, report the UI request and mark the actual viewport unavailable. No zoom or UI query creates a new Profile.

If the pinned UI release supports the documented automation command, `render_swimlane` may accept an optional bounded `highlight_sql` that produces `ts`, `dur`, and `name`, and render it as an official Perfetto Debug Slice Track. Validate it with the same read-only SQL policy as `perfetto_query`. This highlight is a convenience, not a requirement for the first working screenshot; if it cannot be safely supported, the Agent can still query a range and request a focused view.

### Tool contracts

#### `perfetto_query`

Inputs: optional current-Session Profile ID, optional trace-scope ID, one bounded PerfettoSQL statement, and a bounded row limit. It supports schema discovery and iterative read queries; allow only PerfettoSQL constructs verified for the pinned Trace Processor. Session-local analysis tables may be used if they stay in the disposable Trace Processor session. Reject statement batches, source mutation, filesystem access, network access, and unbounded output. Return Profile/scope identity, trace hash, columns, row count, query identity, and truncation state.

#### `render_swimlane`

Inputs: optional current-Session Profile ID and trace-scope ID, optional paired `start_ns`/`end_ns`, optional bounded track selectors, and optional validated `highlight_sql` if supported by the pinned UI. With no range, show an overview. With a range, use the same trace and render a focused screenshot without re-Profiling.

Use Perfetto's supported Embedding API and UI Automation/Startup Commands rather than brittle mouse-coordinate automation. Use Playwright only to host/control the local page and capture the rendered timeline. Prefer documented commands for loading the trace, setting the visible time window, expanding/pinning relevant tracks, and adding an optional SQL Debug Track. Validate command names and arguments against the pinned UI release before implementation.

Save the PNG in the registered workspace and return its path plus a sidecar or equivalent metadata: Profile ID, Case, Candidate digest prefix, trace scope, Trace SHA-256, UI build, requested and displayed ranges, selected tracks, highlighted query digest if present, and screenshot SHA-256. Tell the Agent to call Pi `read` on the image. Report missing tracks, clamped windows, or unsupported data explicitly.

## Perfetto AI Skill adaptation

Review the pinned official Perfetto AI Skill and UI/Trace Processor documentation. Keep a short Mode-local entry point and focused PyPTO workflow references; do not install the Skill globally. The guide should teach the Agent to:

1. Identify a completed Profile and trace scope, then discover the actual tables, columns, event names, units, and tracks.
2. Query narrowly with `perfetto_query`, distinguishing event-duration sums from wall-clock duration when slices overlap.
3. Select a query-supported time interval and call `render_swimlane`; optionally add an SQL Debug Track only when that capability has passed validation.
4. Read the generated PNG with Pi's native `read`, then verify visual observations against SQL results from the same trace hash and scope.
5. Report measured facts, hypotheses, and missing evidence separately. A visible gap does not by itself prove scheduling delay, dependency wait, or hardware saturation.
6. Make Candidate changes through the ordinary Basic workflow and use `ptobench evaluate .` as the correctness and Clean Latency authority.

Do not copy Android, Linux scheduler, NVIDIA/CUDA, or generic GPU metrics/workflows as though they exist in PyPTO traces. Preserve attribution and licenses for any retained upstream text or code.

## Ordered tasks

Tasks 1–8 are offline/read-only work and may use synthetic traces, CPU tests, and existing archived Profiles. Do not collect new device data as a substitute for missing fixtures.

### Task 1 — Pin and validate the official UI automation runtime

Choose a pinned Perfetto UI build compatible with the pinned Trace Processor and confirm the supported packaging/self-hosting method. Validate the official [UI Embedding](https://perfetto.dev/docs/visualization/embedding-the-ui), [UI Automation](https://perfetto.dev/docs/visualization/ui-automation), [Commands Automation Reference](https://perfetto.dev/docs/visualization/commands-automation-reference), and [Deep Linking](https://perfetto.dev/docs/visualization/deep-linking-to-perfetto-ui) behavior against that build: trace loading, time-window control, startup commands, optional `AddDebugSliceTrack`, screenshot selection, and trust/consent prompts. Record the current API's absolute-time and seconds semantics and the conversion from SQL nanoseconds. Pin Playwright and a compatible Chromium binary, including hashes and license/attribution. Prove a synthetic Chrome Trace can be loaded and captured from a loopback-served page with network disabled.

**Acceptance:** Record UI/browser/Playwright versions and hashes, official API references, command payloads, runtime requirements, and license notes. The screenshot succeeds with no GUI, public UI dependency, trace upload, runtime download, or external network. If the official UI cannot be run locally under these constraints, record the blocker and stop before choosing a different renderer.

**Files likely touched:** `reports/prerequisites.md`, `planning/perfetto_skill_audit.md`, attribution note, UI smoke fixture/test.
**Dependencies:** Existing converter/Trace Processor foundation. **Scope:** Medium.

### Task 2 — Reconcile the Mode to the two-tool contract

Make the tool specification, manifest, Broker dispatch, Pi extension registration, tests, and prompt consistently expose exactly `perfetto_query` and `render_swimlane`. Resolve the existing `inspect_slice` manifest mismatch without adding a third Agent-facing tool. Keep every call auditable and bound to the selected Profile.

**Acceptance:** A real Pi registration check reports exactly the two intended active tools; both calls route to the Broker; unknown/legacy tool names fail clearly; tests and docs agree on schemas.

**Files likely touched:** `perfetto_specs.json`, `perfetto_manifest.json`, `tools.py`, bridge and focused tests.
**Dependencies:** None. **Scope:** Small.

### Task 3 — Replace custom PNG drawing with official Perfetto UI capture

Replace the final renderer implementation with the pinned official UI, local trace loading, supported automation APIs, and headless Playwright capture. Keep Profile resolution, archive integrity checks, converter behavior, and the Trace Processor SQL service independent. Load only the selected converted trace into the browser and save screenshots under the registered workspace.

**Acceptance:** A synthetic Trace produces a valid PNG from Perfetto UI. The response and sidecar identify the exact Profile/scope/trace hash and UI build. Archive files are unchanged; runtime makes no external network requests or hardware calls.

**Files likely touched:** `renderer.py` or a Mode-local UI adapter, `resources.py`, renderer tests and runtime config.
**Dependencies:** Tasks 1–2. **Scope:** Medium.

### Task 4 — Add query-selected zoom, tracks, and optional SQL highlighting

Add a focused view driven by `start_ns`/`end_ns` in the PerfettoSQL time coordinate, and supported track selection/expansion. Test nonzero trace origins, range clamping/rejection, unit conversion, multiple scopes, and unaligned clocks. Add `highlight_sql` only if the pinned UI's official Debug Slice Track command is stable and the SQL can be validated with the existing read-only policy. Keep overview and zoom bounded and return explicit metadata for omitted or unavailable tracks.

**Acceptance:** A range returned by `perfetto_query` displays the corresponding interval in Perfetto UI; the returned metadata shows the exact same trace hash/scope, converted request, and actual window read back from the UI. Test an in-range interval and the pinned UI's out-of-range padding. SQL highlights, if enabled, match their query output. Repeated zooms use the same archived Profile and create no Profile/Evaluate event.

**Files likely touched:** UI adapter, tool schema/dispatch, renderer tests and fixtures.
**Dependencies:** Task 3. **Scope:** Medium.

### Task 5 — Update PyPTO Perfetto guidance and Mode prompt

Adapt the Skill's routing, schema discovery, iterative queries, warm Trace Processor usage, and evidence discipline. Replace instructions specific to Python drawing or `reconciliation_sql` with the official UI + Playwright flow. Explain that SQL and screenshots use the same converted Trace content hash but separate parser processes; show how to translate SQL nanoseconds to the UI range; describe native Pi `read` and optional SQL Debug Track.

**Acceptance:** Instructions name only the two registered tools, match their real schemas, make tool use optional, and contain no unsupported platform assumptions or mandatory cause claims. Status reporting distinguishes the newer passing image-input record from the stale blocked field in the older offline summary; the blocker record remains historical.

**Files likely touched:** `knowledge/perfetto/`, `instructions.md`, `prompt.py`, report references, attribution.
**Dependencies:** Tasks 1–4. **Scope:** Small to medium.

### Task 6 — Verify bounded SQL, identity matching, and cleanup

Keep the existing query limits and Trace Processor confinement. Add only the checks required by the UI integration: selected trace hash is identical at query/render boundaries, UI window uses the SQL time coordinate, arbitrary highlight SQL follows the same safety policy, and browser/UI resources close on Broker exit or profile/scope change.

**Acceptance:** Focused CPU tests cover valid and rejected SQL, result bounds, mismatched Profile/scope/hash, renderer time conversions, local-only browser traffic, interruption, and subprocess/browser cleanup. The source archive remains unchanged.

**Files likely touched:** Trace/UI service tests, query tests, focused tool tests.
**Dependencies:** Tasks 3–4. **Scope:** Small to medium.

### Task 7 — Run offline and existing-Profile end-to-end acceptance

Run the focused CPU suite, synthetic Trace UI tests, and one completed archived combined Profile through converter → SQL query → Perfetto UI overview/zoom → workspace PNG. Verify Pi can read the actual Perfetto UI screenshot, not only a synthetic chart, using the current Mode Provider/model through the normal preflight. No new device Profile or Evaluate is needed for this task.

**Acceptance:** Report the commands/results, exact archived Profile event and Trace hash, query/range/image evidence, current-model image interpretation, tool-call audit, archive immutability, and hardware-action counts. The Agent can query, choose a time range, inspect the image, and query again without another Profile.

**Files likely touched:** `reports/acceptance/`, focused integration tests, README status.
**Dependencies:** Tasks 1–6. **Scope:** Medium.

### Task 8 — Freeze the implementation and readiness report

Review the Mode boundary and report current completion state. Confirm exactly two tools, no PTOAnalyzer import, no public/shared PTOBench changes, reproducible local UI/browser setup, concise Agent instructions, and no unsupported claims. List unresolved limits and a proposed experiment only if offline evidence shows it is needed.

**Acceptance:** A reviewer can reproduce the offline checks from the report; all plan checkboxes through Task 8 have direct evidence. This checkpoint does not require a hardware run.

**Dependencies:** Task 7. **Scope:** Small.

## Pause before device-backed work

After Task 8, stop before any new NPU/device-backed `profile`, `evaluate`, or real Agent optimization Session. Report the exact proposed Case, archived/new Profile, Candidate, command or Session configuration, expected Profile/Evaluate/device-action counts, and why the existing archived evidence is insufficient. Wait for explicit user approval before that action. A missing artifact, a passing offline suite, or elapsed time is not approval.

Offline CPU/UI tests, current-model Pi image reading, and read-only use of the existing archived Profile may proceed without this gate. Do not run a new Profile merely to make a test fixture.

### Task 9 — Optional approved real-Agent pilot

Only after explicit approval, run a small, matched Basic versus `basic_wiki-perfetto` pilot on the minimum number of representative existing Formal/Held-out Cases needed to observe tool use. Reuse available Profile data where possible. Keep model, Candidate, optimization task, and hardware-action allowance matched. Record whether the Agent chooses SQL, renders a view, reads the actual image, uses evidence in its Candidate decision, and evaluates its result.

**Acceptance:** Report Session and Profile IDs, tool/query/image evidence, Candidate changes, evaluation outcomes, hardware actions, wall-clock/tokens, and limitations. Treat a small pilot as a feasibility check, not a general performance claim.

**Dependencies:** Task 8 and explicit approval. **Scope:** Medium.

## Definition of done

- [x] Exactly two custom tools are registered and their schemas, Broker routing, prompt, and tests agree.
- [x] `perfetto_query` is bounded and confined to the selected Trace Processor session.
- [x] `render_swimlane` uses the pinned official Perfetto UI and headless Playwright; no hand-written timeline renderer remains on the accepted path.
- [x] SQL and screenshots identify the same validated Profile, scope, and converted Trace SHA-256; UI range conversion and viewport readback from SQL nanoseconds are tested.
- [x] Agent can use SQL to choose an interval, obtain an official UI screenshot without re-Profiling, and view it through Pi `read`.
- [x] Local UI/browser startup requires no desktop, public trace viewer, trace upload, runtime download, or external network.
- [x] Unsupported tracks, timestamps, dependencies, and causes are not invented; observations and hypotheses remain distinct.
- [x] CPU tests, synthetic Trace tests, existing archived-Profile acceptance, and image-read evidence are recorded.
- [x] No PTOBench public/shared code, PTOAnalyzer, or other Mode was modified.
- [x] Any real-device/Agent experiment remains behind the explicit approval pause.

## Key risks

| Risk | Handling |
|---|---|
| Perfetto UI embedding or automation API changes between builds | Pin the UI and validate exact commands against that build before renderer work. |
| Browser UI and CLI Trace Processor have separate in-memory state | Bind both to the same immutable converted Trace hash and echo Profile/scope identity. |
| UI controls use absolute seconds while SQL returns nanoseconds | Convert at one adapter boundary; test nonzero origins and round-trip displayed ranges. |
| Headless Chromium or UI assets are absent on the host | Provision pinned assets before a Session; fail closed, never download during an Agent run. |
| Large Trace makes repeated UI loading expensive | Cache the screenshot by trace hash, range, track configuration, and UI version; consider a warm browser only if measurements justify it. |
| Screenshot is generated but the model does not receive image pixels | Test the actual output via Pi `read` and record the effective Provider/model and image block. |
| Agent treats a gap as a proven bottleneck | Skill guidance separates measured facts, hypotheses, and missing evidence. |
| Current tool list differs across files | Treat Task 2 as a prerequisite and test the active Pi registration, not only static JSON. |

## Explicit non-goals

- Modify PTOBench public/shared interfaces, profile capture defaults, or other Modes.
- Change standalone or copied PTOAnalyzer code, or add its nine tools here.
- Collect Profile/Evaluate data automatically or force the Agent to call either tool.
- Use Python/Matplotlib as the final swimlane implementation.
- Depend on a public Perfetto UI, upload traces, or download UI/browser binaries inside a Session.
- Add a third Agent tool unless evidence demonstrates a required non-overlapping capability and the design is revised.
- Infer missing instrumentation, causal bottlenecks, or cross-device clock alignment from pictures or SQL alone.
- Run a broad 75-Case Profile sweep solely to validate this Mode.
