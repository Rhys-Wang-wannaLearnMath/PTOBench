# Stage 2 Plan: Pi tool uptake and PyPTO Perfetto Skill

Updated 2026-11-20. Stage 2 is complete. Stage 1's official Perfetto UI/Playwright renderer and the two Mode-local tools are complete; the Stage 2 Skill delivery, offline gates, and bounded live uptake trial now also pass.

## Goal and boundaries

Make `perfetto_query` and `render_swimlane` a working, evidence-linked analysis path in `basic_wiki-perfetto`; give Pi a comprehensive, Mode-local Perfetto Skill that preserves applicable generic PerfettoSQL/Trace Processor capabilities while replacing platform-specific examples with verified PyPTO workflows.

All implementation changes stay under `modes/basic_wiki-perfetto/`. Do not change PTOBench public/shared code, the standalone or copied PTOAnalyzer, `basic_wiki-tool`, or other Modes. The user authorized a bounded NPU-backed Agent test for this Stage; the planning work itself did not start a Session, Profile, Evaluate, or NPU action.

## What the existing evidence says

In the completed `deepseek_v4.sparse_attn_flash` treatment (`20261120T045524Z_444f8d147e01`), Pi 1.5.2 registered both custom tools as active, but its 55 recorded tool calls were only to `bash`, `read`, and `edit`. The Perfetto Broker has no calls and no generated image was read. The Agent read the Perfetto guide, profiled, then inspected raw profiling files with Bash. The prompt described the Perfetto tools as optional and explicitly permitted skipping them. The report is [`../../reports/acceptance/task9_pilot.md`](../../reports/acceptance/task9_pilot.md); supporting records are summarized in [`INVESTIGATION.md`](INVESTIGATION.md).

This is evidence that the tool path was registered but not selected. It does not prove whether the model received the custom schemas in its request, and it does not establish a Broker execution fault. The next implementation and tests must separate Pi registration, active-tool schemas, model-issued calls, Broker results, image reads, and evidence use. Pi 1.5.2 supports `--skill <path>`; the current Mode copies a guide into the workspace and asks Pi to read it manually, but does not load it through that native option.

## Data boundary: Perfetto adds to the Profile workflow

PTOBench's combined Profile produces Compiler, Runtime, and PMU evidence. The two Perfetto tools analyze the Runtime swimlane records after conversion; they do not replace or fully represent the raw Profile.

- Keep the original Profile artifacts available to the Agent through the existing workspace and normal read/search tools. Do not hide, remove, relocate, or specially restrict Compiler reports, Runtime artifacts, PMU CSVs, or other Profile outputs as part of this Stage.
- `perfetto_query` and `render_swimlane` are additional read-only ways to inspect the converted Runtime timeline. Their SQL tables do not automatically include compiler reports, PMU CSV data, `deps.json`, or facts absent from the collected swimlane trace.
- The Skill should route a question to the evidence that actually contains it: query the converted trace for recorded timed events and flows; read the relevant raw Profile artifact for compiler or PMU information; use both when they support the same question. Never imply that trace conversion imports or reconstructs evidence from the other Profile components.
- Direct raw-artifact inspection remains allowed. The first-pass tool workflow is required to validate this Mode's Perfetto integration, not to block other useful evidence or replace ordinary Basic optimization.

## Tool cooperation contract

The SQL tool and the renderer must work as two views of one selected Runtime trace, not as independent analyses:

1. Select a completed combined Profile and, when needed, one converter-produced trace scope. `perfetto_query` and `render_swimlane` must resolve to the same Profile event, scope, and converted-Trace SHA-256.
2. Use `perfetto_query` to discover the actual schema/events and identify a measured time window or event set. SQL `slice.ts`/`slice.dur` values use Trace Processor nanoseconds.
3. Pass the selected absolute window to `render_swimlane` as `start_ns`/`end_ns`. When useful, pass a bounded `highlight_sql` that returns `ts`, `dur`, and `name`, so the queried rows appear as Perfetto's SQL Debug Slice Track in the image.
4. Read the returned PNG with Pi's native `read`; use the sidecar's actual displayed window and trace identity. Compare visual observations with SQL rows from the same Profile/scope/hash, and query a narrower interval if that resolves a concrete question.
5. Keep observations, measured values, and hypotheses distinct. Neither an image nor an idle interval alone proves a cause.

Overview, focused render, SQL queries, and re-queries reuse the existing Profile and do not create hardware actions. A new `ptobench profile .` request does consume the Session's Profile/Evaluate action budget.

## Design decisions

1. **Make the first Perfetto pass explicit in this experimental Mode.** When a valid current-Session combined Profile exists, before the first Candidate edit the Agent calls `perfetto_query`, renders an overview with `render_swimlane`, and uses Pi `read` on the returned PNG. If the Profile is absent and the Session permits profiling, create it before edits. Later zooms and queries remain Agent-directed.
2. **Keep raw Profile access intact.** The Agent can still inspect all original Compiler, Runtime, and PMU artifacts. Perfetto analysis supplements those paths; it does not replace them or impose a new access restriction.
3. **Load a Mode-owned Skill natively.** Verify the exact Pi 1.5.2 `--skill` behavior and the isolated path mapping, then pass the frozen Mode-local Skill through the verified CLI path. Do not install or alter a global or upstream Skill.
4. **Adapt the useful official Skill comprehensively, not literally.** Build a source-to-adaptation matrix for the pinned upstream revision. Retain useful general Perfetto methods; exclude platform workflows that assume Android, Linux CPU scheduling, NVIDIA/CUDA, trace capture, or data absent from PyPTO. Add PyPTO procedures only where the artifact schema, units, capture level, and source relationship have been verified.
5. **Keep query power broad where safe and honest about limits.** Map official PerfettoSQL methods against the pinned Trace Processor and the current bounded Broker interface. Document supported syntax and limits. Add a capability only when an official workflow needs it and it can remain read-only, session-local, and bounded; never enable arbitrary SQL file access, source mutation, network access, or unbounded output.
6. **A live registration is not uptake.** Completion requires model-issued calls, successful Broker replies, a native image read, and a recorded use of evidence—not just active tool names or an image path.

## Target Agent flow

For a valid combined Profile, the initial analysis before Candidate edits is:

1. Read the Case contract and the local Perfetto Skill entry point.
2. Call `perfetto_query` for a small schema/event inventory and at least one useful bounded measurement.
3. Call `render_swimlane` for an overview of the same Profile/scope and inspect its PNG with Pi `read`.
4. Use a query-selected focused range and optional SQL Debug Slice Track when a specific question warrants it; query/image identity must match.
5. Consult raw Compiler, Runtime, and PMU artifacts as relevant. The Skill explains which source answers which question and does not claim all sources are represented in SQL.
6. Decide whether there is evidence relevant to a Candidate change, then proceed with the usual Basic edit/evaluate flow.

The model may skip a step only for a concrete recorded reason: no permitted or valid Profile, missing/corrupt required Runtime trace inputs, no relevant trace data for the question, or a tool failure after one bounded retry. Other Profile artifacts remain readable even when a Perfetto input is unavailable. A fallback must say which evidence path was unavailable; it must not claim Perfetto analysis succeeded.

## Skill content and completeness target

Use a short Skill router plus focused references/workflows. Review every file or coherent group in the pinned official Skill tree in [`../../planning/perfetto_skill_audit.md`](../../planning/perfetto_skill_audit.md), and update the audit to reflect what Pi actually receives. Each group must be retained, PyPTO-adapted, excluded with a data/platform reason, or marked unsupported by the verified tool surface.

Preserve useful, general Perfetto capabilities where supported by the pinned Trace Processor and Broker:

- Setup/version identity and local Trace Processor lifecycle; load once, reuse the warm session, and close cleanly.
- Schema/table/column and event discovery before writing assumptions; query iteration with bounded output.
- PerfettoSQL SELECT/CTE patterns, joins and aggregates, event arguments, packaged modules, and safe session-local analysis tables; describe other constructs only if the Broker accepts and tests them.
- Timed slices/tracks, parent-child and flow relationships, interval intersection/union/overlap, concurrency, and wall-clock reasoning where the imported trace contains the required records.
- Evidence-led reporting: state source, query/window, units and scope; distinguish measured facts from hypotheses and identify missing instrumentation.
- The query-to-image loop above, including focused windows and SQL Debug Slice Track when available.

Provide PyPTO-specific workflows for Profile selection/provenance, converter output and scope inventory, timestamp units/origins, observed AIC/AIV/Scheduler/Orchestrator tracks, and PMU/compiler artifact routing. Validate each example against the pinned Trace Processor and an archived or synthetic converted PyPTO trace. Keep `chip_swimlane_records.json`, `deps.json`, converted Trace tables, PMU CSV, and compiler reports explicitly distinct. Do not assume rank/dispatch scopes share a clock, that a flow exists because dependencies exist elsewhere, or that a capture level records every scheduler detail.

Exclude Android memory/jank/heap/recording workflows, Linux host CPU scheduling, NVIDIA/CUDA and other vendor GPU counters/thresholds, and any generic GPU or accelerator interpretation that the PyPTO data cannot substantiate. Keep exclusions in the audit matrix, not in Agent-facing guidance as available capabilities.

## Ordered implementation tasks

### Task 1 — Verify Pi's Skill and tool delivery path

Inspect Pi 1.5.2's actual CLI, the effective Mode launch command, the sandbox mount map, and the extension registration path. Test native loading of a Mode-local Skill from the Session workspace and establish which registration signals are observable. Determine whether request/tool schemas can be recorded without capturing credentials or full provider payloads. Use a controlled Pi call if static evidence cannot prove model-side schema delivery.

**Acceptance:** A sanitized diagnostic report distinguishes native Skill loading, extension registration, active tools, model-issued tool call, Broker execution, and what the provider path cannot expose. It names the verified path and avoids claiming that a registered tool was necessarily presented to or selected by the model.

**Files likely touched:** `reports/acceptance/stage2/diagnosis.md`, focused Mode tests/support if needed. **Dependencies:** Investigation in [`INVESTIGATION.md`](INVESTIGATION.md). **Scope:** Small.

### Task 2 — Finish the official Perfetto Skill audit

Reconcile the pinned 57-file upstream tree with the actual Mode-local Agent-visible bundle. Classify every file/group and identify reusable generic methods, PyPTO evidence requirements, unsupported Broker features, platform-specific exclusions, and license/attribution obligations. Compare the useful SQL examples and workflows against the pinned Perfetto v59.1 binary, rather than copying examples by title alone.

**Acceptance:** The matrix has no unreviewed upstream group; every retained/adapted method has a PyPTO input and verification method, and every exclusion has a factual reason. License notices are preserved for any copied text/code. **Files likely touched:** `planning/perfetto_skill_audit.md`, `references/ATTRIBUTION.md`. **Dependencies:** Task 1. **Scope:** Small to medium.

### Task 3 — Build the complete PyPTO-adapted Skill bundle

Create a Pi Skill router and focused general PerfettoSQL/Trace Processor references plus PyPTO workflow notes. Preserve broad applicable analysis methods; remove irrelevant platform workflows. Map each query pattern to the actual bounded `perfetto_query` interface. Extend the Broker validator/tests only for demonstrated, safe needs; document unsupported constructs and provide supported alternatives. Keep raw Profile artifact access intact and explain its relationship to converted trace data.

**Acceptance:** The router and references cover the completeness target above. Every shipped SQL example executes against the pinned Trace Processor on a synthetic or archived converted PyPTO trace. Examples and claims identify units, source, scope, and required records; they do not imply PMU/compiler data are SQL tables or infer missing events. The excluded Android/Linux-scheduler/NVIDIA/GPU material is absent from the Agent-facing bundle.

**Files likely touched:** `knowledge/perfetto/`, `perfetto_query.py` and focused tests only if required, audit/attribution files. **Dependencies:** Task 2. **Scope:** Medium; split any validator expansion into its own focused change if it exceeds the bounded query module and tests.

### Task 4 — Validate SQL-to-swimlane cooperation and raw Profile access

Exercise an inventory query, event/time-window query, renderer overview, focused render, and optional `highlight_sql` Debug Slice Track against the same converted trace. Verify the renderer consumes the query-selected absolute SQL nanosecond range and reports the actual UI range. Separately verify that the Agent workspace still exposes the original combined Profile artifacts for Compiler, Runtime, and PMU inspection.

**Acceptance:** Query and render replies match on Profile event ID, scope ID, and Trace SHA-256; the focused screenshot and SQL Debug Track correspond to returned SQL events; Pi `read` receives the PNG. A read-only regression check confirms the relevant original Profile files remain readable and unmodified. If a Profile component has no corresponding trace table, the guide points to the raw source instead of implying coverage.

**Files likely touched:** focused tests and `reports/acceptance/stage2/offline_tool_flow.json`. **Dependencies:** Task 3. **Scope:** Medium.

### Task 5 — Load the Skill and require the first-pass workflow

Use the verified native Pi Skill mechanism with the frozen Mode-local bundle. Update the prompt and instructions so a valid completed Profile requires a bounded query, overview render, and native image read before the first Candidate edit. State that the original raw Profile remains available; route compiler/PMU questions to those artifacts. Keep zooms and additional SQL optional, and preserve explicit failure/data-gap handling. Do not make direct raw-file reading an error or block ordinary optimization after this initial integration check.

**Acceptance:** A Pi launch test proves the Skill is available through the native path and both tool specs are active. Prompt tests verify the required sequence, tool cooperation/identity check, intact raw-artifact access, valid skip reasons, and separation of tool calls from hardware actions. The effective instructions name the two registered tools and the native Pi `read` operation accurately.

**Files likely touched:** `runner.py`, `prompt.py`, `instructions.md`, `tests/test_mode.py`, Skill files as needed. **Dependencies:** Tasks 1 and 3–4. **Scope:** Medium.

### Checkpoint A — Offline integration

- [x] Focused Mode tests pass and only `modes/basic_wiki-perfetto/` changed.
- [x] Pi loads the Mode Skill natively and registers exactly the intended two tools.
- [x] Offline Broker integration proves SQL and render use the same Profile/scope/Trace hash; the image path can be opened by Pi `read`.
- [x] SQL-selected interval and optional Debug Slice Track agree with query output; requested and actual displayed ranges are recorded.
- [x] Original Compiler, Runtime, and PMU Profile files remain readable; no source artifact is modified.
- [x] Every retained Skill example and reference is validated or explicitly marked as unavailable/unsupported.

### Task 6 — Add nonredundant uptake acceptance checks

Reuse the existing unit, converter, Trace Processor, and browser/UI suites. Add only missing checks for native Skill loading, the required first-pass prompt, Pi-issued tool calls, successful Broker responses, query/render identity, native PNG read, original Profile readability, and event ordering. The checker must report each layer independently rather than treating registration as invocation. Use a controlled offline Pi call with an archived Profile if the test harness can do so without NPU actions; it supplements, but does not replace, the model-backed live uptake test.

**Acceptance:** The checker fails on registration without calls, failed Broker results, mismatched Profile/scope/hash, an unread image, changed raw Profile inputs, or a Candidate decision preceding the required initial pass. It performs no `ptobench profile` or `evaluate` action.

**Files likely touched:** `tests/`, a small Mode-local evidence checker, `reports/acceptance/stage2/`. **Dependencies:** Checkpoint A. **Scope:** Medium.

### Checkpoint B — NPU trial readiness

- [ ] The same Case/environment and seed Candidate are verified against current inventory.
- [ ] Offline gates pass, Session action budget and finish verification are recorded, and the trial can use a completed combined Profile.
- [ ] Native session and Broker evidence capture is enabled without credentials or full sensitive provider payloads.

### Task 7 — Run one bounded real Pi/NPU uptake trial

Run one fresh `basic_wiki-perfetto` Session on `deepseek_v4.sparse_attn_flash`, after verifying its current seed Candidate, provider/model, and device configuration. Use the normal Session lifecycle and a maximum of two accepted Profile/Evaluate hardware actions: one combined Profile and at most one Evaluate if the Agent edits. The normal finish verification is separately configured. No Basic control or broad Case sweep is needed; this test measures tool uptake, not optimization benefit.

**Acceptance:** Native Pi transcript proves model-issued `perfetto_query` and `render_swimlane` calls; Broker records prove successful execution on one Profile/scope/Trace hash; Pi `read` receives the matching rendered PNG before the Agent's Candidate decision. Record whether compiler/runtime/PMU raw evidence was also consulted where relevant. Report Profile/Evaluate/finish counts, image/query identity, evidence use, and any failure. Tool calls and zooms use no hardware actions.

**Files likely touched:** one Stage 2 experiment config and `reports/acceptance/stage2/uptake_trial.md` plus sanitized evidence. **Dependencies:** Checkpoint B and Task 6. **Scope:** Small.

### Task 8 — Diagnose and close uptake

Review the transcript and records by layer: Skill activation, tool schema availability, model selection, Broker execution, trace identity, image ingestion, and use of evidence. If the model skips a required call, fix the specific Mode-local issue supported by evidence and run at most one justified retry after the offline checks pass. Consider a deterministic pre-edit guard only if the Pi extension API supports a small, testable Mode-local implementation; do not claim guaranteed uptake from stronger wording alone. If no safe enforcement path exists or the retry still skips, report the unresolved blocker directly and leave Stage 2 incomplete rather than counting registration as success.

**Acceptance:** Either the real Pi/NPU trial passes the uptake criteria, or a final report states the specific unresolved failure layer with direct evidence. Any retry has a documented cause and stays within the same action cap. No unsupported success claim is made.

**Files likely touched:** evidenced Mode-local prompt/launch/Skill/tests, final Stage 2 report. **Dependencies:** Task 7. **Scope:** Small to medium.

## NPU action policy

The user authorized NPU-backed testing as part of this Stage. Do not start it until Checkpoint A and Checkpoint B pass. The first live trial is one Session on the representative Case, capped at one combined Profile plus at most one Evaluate, with finish verification kept separately configured. Permit no more than one evidence-justified retry after fixing a Mode-local issue; do not repeat NPU work for failures reproducible offline. No control arm or Case campaign is planned.

## Completion criteria

- [x] The previous zero-call result is explained with evidence and registration is distinguished from model invocation.
- [x] Pi natively loads the Mode-local Skill and the first-pass instructions cause actual model-issued calls to both tools.
- [x] The query-to-image loop uses the same Profile, trace scope, and converted-Trace SHA-256; SQL-selected windows/highlights correspond to the rendered view.
- [x] Pi reads the actual image and the Agent uses trace observations appropriately.
- [x] The complete useful generic Perfetto Skill surface is represented in focused references, with verified PyPTO workflows and a disposition for every pinned upstream group.
- [x] Original PTOBench Profile outputs—including Compiler, Runtime, and PMU evidence—remain readable and are correctly distinguished from converted SQL trace data.
- [x] Examples execute against the pinned Trace Processor within the safe bounded Broker interface; absent evidence and unsupported analyses are stated accurately.
- [x] Offline tests and one real NPU-backed Pi Session verify uptake; no retry was needed.
- [x] All implementation changes remain Mode-local; no public PTOBench code, PTOAnalyzer, or other Mode changed.

## Risks and handling

| Risk | Handling |
|---|---|
| Active-tool registration does not prove what schemas the model received | Test the pinned Pi/provider call path and report the limits of available schema evidence. |
| Native Skill path is not mounted or loaded in the isolated launch | Verify the actual command and mount path before prompt changes; test the Session-local frozen Skill. |
| Strong prompt wording still does not trigger calls | Treat the live call as an acceptance gate; diagnose by layer, and add a Mode-local pre-edit guard only if the Pi API supports it safely. |
| Official SQL example relies on a table/module absent in v59.1 or PyPTO trace | Test against the pinned binary and real/synthetic converted traces; give a supported alternative or mark it unavailable. |
| Skill implies one Profile component is visible in another | Maintain a source map: converted trace for recorded Runtime events, raw Profile artifacts for Compiler/PMU and other sources. |
| Query and screenshot become detached | Match Profile ID, scope ID, Trace SHA-256, requested range, actual UI range, and highlight query in evidence. |
| Broader SQL capability weakens isolation | Expand only session-local, read-only, resource-bounded constructs; keep arbitrary file access, source mutation, and network disabled. |
| Profile budget is spent without proving tool use | Require query/render/read in the live acceptance; cap the trial at one Profile and one optional Evaluate. |

## Non-goals

- No changes to PTOBench public/shared interfaces or common Agent lifecycle.
- No global installation of Perfetto AI Skill and no copying Android, Linux scheduler, NVIDIA/CUDA or unsupported hardware conclusions into PyPTO guidance.
- No restriction or replacement of direct access to the original combined Profile artifacts.
- No repeated profiling, Basic control arm, broad Case sweep, or performance-benefit claim.
- No claim that a Perfetto tool call, SQL result, Debug Track, or visible timeline gap by itself proves a root cause.
