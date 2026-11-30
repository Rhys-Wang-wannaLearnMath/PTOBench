# `basic_wiki-perfetto` Stage 2 Checklist

Follow [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md); baseline evidence is in [INVESTIGATION.md](INVESTIGATION.md). Keep implementation changes Mode-local. The user authorized one bounded NPU-backed uptake trial. Do not start it before Checkpoint A and Checkpoint B pass.

## Phase 0 — Existing evidence

- [x] Inspect the prior live treatment's native Pi transcript, tool registration, Broker archive, prompt, and frozen Skill copy.
- [x] Confirm both custom tools were registered/active but neither was called; record the Agent's direct inspection of raw Profile files and the optional prompt wording.
- [x] Confirm the current Mode bundles a short guide and Pi 1.5.2 supports native `--skill`, which the current launch does not pass.
- [x] Record evidence and limits in [`INVESTIGATION.md`](INVESTIGATION.md).

## Phase 1 — Pi delivery and adapted Skill

- [x] **Task 1:** Verify Pi native Skill loading, isolated file mapping, extension registration, active tool specs, and available evidence of model-side schema delivery.
- [x] **Task 2:** Complete the pinned official Skill source-to-PyPTO coverage matrix, including generic methods to retain, data-dependent workflows to adapt, irrelevant workflows to exclude, tool limitations, and attribution.
- [x] **Task 3:** Build a comprehensive local Skill router/references with broad applicable PerfettoSQL and Trace Processor methods plus fact-checked PyPTO workflows. Execute examples against the pinned Trace Processor and a converted PyPTO trace.
- [x] **Task 4:** Validate query-to-swimlane cooperation: same Profile/scope/Trace hash, query-selected time ranges, optional SQL Debug Slice Track, actual displayed-window metadata, native PNG read, and continued read access to original Compiler/Runtime/PMU Profile artifacts.
- [x] **Task 5:** Load the frozen Mode Skill using Pi's verified native path. Make query → overview → image-read the required first pass before Candidate edits when a valid combined Profile is available; preserve raw Profile access and evidence-based fallbacks.

### Checkpoint A — Offline integration

- [x] Focused Mode tests pass; no PTOBench public/shared code, PTOAnalyzer, or other Mode changed.
- [x] Pi launches with the local Skill loaded and the intended two custom tools active.
- [x] Offline tool flow verifies matching Profile event ID, trace scope, and converted-Trace SHA-256 across SQL and render results.
- [x] Query-selected ranges/highlights match the SQL output and image metadata; Pi `read` can open the generated PNG.
- [x] Original combined Profile files, including Compiler, Runtime, and PMU evidence, remain readable and unchanged.
- [x] Retained Skill examples pass targeted validation; unsupported evidence and workflows are explicit.

## Phase 2 — Uptake checks and live trial

- [x] **Task 6:** Add minimal nonredundant acceptance checks for Skill loading, required prompt flow, Pi-issued calls, Broker success, matching trace identity, image read, raw Profile readability, and evidence ordering. Keep registration and invocation results separate.

### Checkpoint B — NPU trial readiness

- [x] Offline gates pass.
- [x] Verify the current Case seed, model/provider, device configuration, Session budget, and finish-verification settings.
- [x] Confirm sanitized Pi transcript and Broker evidence will be retained without credentials or unnecessary provider payloads.

- [x] **Task 7:** Run one real Pi/NPU uptake Session on `deepseek_v4.sparse_attn_flash`. Limit budgeted actions to one combined Profile and at most one Evaluate; finish verification remains separately configured. Require Pi calls to `perfetto_query`, `render_swimlane`, and native `read` before the Candidate decision.
- [x] **Task 8:** Diagnose the result by layer. If a required call is missed, fix the evidenced Mode-local cause and allow at most one justified retry after offline checks pass. Do not count registration or stronger wording alone as successful uptake.

### Checkpoint C — Uptake result

- [x] Native Pi transcript proves model-issued calls to both tools and image reading before the Candidate decision.
- [x] Broker results prove query/render used the same Profile event, scope, and Trace SHA-256; selected SQL range/highlight matches the rendered result.
- [x] Report evidence use, original Profile artifacts consulted, hardware-action counts, Candidate/Evaluate outcome, image/query identity, and any remaining failure.

## Completion

- [x] The prior zero-call result is explained with evidence, with registration distinguished from model invocation.
- [x] Pi natively loads the comprehensive PyPTO-adapted Perfetto Skill and actually calls both tools in the live Session.
- [x] SQL and swimlane are coordinated views of one trace, and the Agent reads and uses the rendered image appropriately.
- [x] Original PTOBench combined Profile artifacts remain readable; compiler and PMU facts are not misrepresented as SQL trace data.
- [x] The useful generic Perfetto methods are covered and verified; Android/Linux scheduler/NVIDIA/GPU assumptions unsupported by PyPTO are excluded.
- [x] Offline and live checks pass; the live evidence and the offline focused/highlight evidence are recorded separately.
- [x] Any live retry is evidence-driven and limited to one; all implementation changes remain within `modes/basic_wiki-perfetto/`.
