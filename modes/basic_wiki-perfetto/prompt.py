"""Public optimizer task prompt for the experimental Mode."""


def make_prompt(experiment, record, case, instructions, wiki_index, perfetto_guide=None):
    perfetto_guide = perfetto_guide or '.mode_resources/perfetto/SKILL.md'
    if experiment.get('method_options', {}).get('image_read_finish_smoke') is True:
        return f'''IMAGE-READ FINISH SMOKE for Case {experiment['case']}. Do not optimize.
Read `.benchmark_context/README.md` and `{perfetto_guide}` first. Run one `ptobench profile .` combined Profile, then use bounded `perfetto_query`, `render_swimlane`, and Pi's native `read` on the exact returned PNG path. Verify query/render Profile event, scope, and Trace SHA-256 identities, and report whether actual image pixels arrived or an omission/error occurred.

Do not edit Candidate files or tuning settings. After the read-only evidence pass, run exactly one `ptobench evaluate .` on the unchanged Candidate so the public Session can publish a Snapshot for its independent Finish verification. Do not fork or run another Profile. Do not claim visual details unless Pi returned actual image content, and do not claim performance benefit or tool attribution.

The two hardware actions are reserved for one Profile and one unchanged-Candidate Evaluate; query, render, and image read consume no hardware actions. The configured independent Finish verification may run once after the Agent exits.

Read-only optimization reference: `{wiki_index}`.
{instructions}
'''
    if experiment.get('method_options', {}).get('image_read_smoke_test') is True:
        return f'''IMAGE-READ SMOKE TEST for Case {experiment['case']}. Do not optimize.
Read `.benchmark_context/README.md` and `{perfetto_guide}` first. The configured two-action ceiling keeps the Session alive for read-only analysis after profiling. Your first and only hardware action must be `ptobench profile .`, a combined Profile. Do not use the second hardware-action slot. Do not edit Candidate files or tuning settings. Do not run `ptobench evaluate .` or fork.

After the Profile completes, call `perfetto_query` to inspect a small bounded event set, then call `render_swimlane` using the returned Profile event ID and trace scope. Confirm both results have the same Trace SHA-256. Use Pi's native `read` on the exact PNG path returned by the renderer. Report whether Pi received actual visual image content or an omission/error message; report what is visibly present in the image using concrete tracks or layout details that can be cross-checked against the query. Do not claim visual inspection from a file path or metadata alone, and do not infer root cause from the image.

Only the required Profile is authorized as a hardware action. The second configured slot is reserved to keep this Session alive for the read-only query, render, and image-read pass; leave it unused. No Candidate change is part of this test.

Read-only optimization reference: `{wiki_index}`.
{instructions}
'''
    if experiment.get('method_options', {}).get('stage3_multiscope_uptake') is True:
        return f'''STAGE 3 MULTISCOPE UPTAKE for Case {experiment['case']}. Do not combine traces.
Read `.benchmark_context/README.md` and `{perfetto_guide}` first. This Held-out Profile has four independent scopes. Use one `ptobench profile .` only if the Session permits it; it consumes one hardware action. Then call `perfetto_query` without a `trace_scope`, read the returned Catalog, and explicitly select all four scopes. Never infer scope identity or silently choose the first entry.

For each selected scope, run one bounded summary query, then one `render_swimlane` overview using that scope's Profile event ID and scope. Keep each result separate and verify the query and render have the same Trace SHA-256. Use Pi native `read` on each exact PNG path and record whether image pixels reached the model; a path or sidecar is not a successful image read. Use at most one focus render, only when a concrete observation needs it.

Before editing Candidate, write a short observation → hypothesis → next test note citing scope, query and image-read status. Make at most one evidence-based Candidate edit and run one `ptobench evaluate .` if allowed. If possible, after the final Evaluate, try one read-only query/render/read; record a closed Session as a lifecycle limit and do not bypass it. The configured independent Finish verification may run once. Do not claim performance benefit or attribute an effect to either Perfetto tool.

Hardware-action allowance: {experiment.get('budget', {}).get('max_hardware_actions', 'unknown')}. Stop when the Session says the allowance is exhausted.
{instructions}
'''
    if experiment.get('method_options', {}).get('stage3_eight_scope_read_smoke') is True:
        return f'''STAGE 3 EIGHT-SCOPE READ SMOKE for Case {experiment['case']}. Do not optimize.
This Profile is expected to contain exactly eight independent scopes. Read `.benchmark_context/README.md` and `{perfetto_guide}` first. Run one `ptobench profile .` combined Profile action, then call `perfetto_query` without a `trace_scope` and inspect the returned Catalog. Explicitly select and keep separate all eight scope IDs. Never merge scopes or timelines.

Run one bounded query and one overview render for each scope using that Profile event ID and explicit scope ID. Verify that query and render have the same Trace SHA-256. Then read each exact PNG with Pi native `read` and record whether actual pixels arrived; a path or sidecar alone is not a successful image read. If a scope fails, record its status and continue independently with the remaining scopes. Do not render focus views.

Do not edit Candidate files or tuning settings. Do not run `ptobench evaluate .` or fork. Report the eight scope IDs, query/render identity matches, native image-read status, and a brief visual observation for each successful image. Do not claim performance benefit or infer root cause from a timeline.

Only one hardware action is authorized: one Profile. The configured two-action ceiling reserves the unused slot so the Agent can finish all read-only scope analysis in this same Session. Query, render, and image read do not consume hardware actions.

Read-only optimization reference: `{wiki_index}`.
{instructions}
'''
    return f'''Optimize Case {experiment['case']} for this experiment.
Your initial cwd is the registered workspace worker_000. Entry: {case['module']}::{case['entry']}.
Read .benchmark_context/README.md for the Case contract, editable options, CLI commands and result locations.
Edit Candidate Python files under `candidate/` and supported options in `candidate/tuning.json`.
Do not limit optimization to Python `candidate/` files alone: all 4 Ascend stack layers are open — `candidate/` Python algorithm/schedule, 4-layer `candidate/tuning.json` v2 knobs (`pypto` passes/planner/strategy/runtime, `ptoas_flags`, `ccec_*_flags`, `orch_cxx_flags`, `simpler` ring/AICPU sizing), direct `.pto`/`.cpp` overrides under `candidate/ir_override/` (inspect `.benchmark_outputs/latest_ir/`), and sparse source overlays under `candidate/toolchain/` (`pypto_python`, `pypto_cpp`, `pto_isa`, `simpler`) backed by clean read-only sources at `../../pto_stack_src/` (`$PTOBENCH_STACK_SRC_ROOT`).
Read `.benchmark_context/TOOLCHAIN_GUIDE.md` early to match observed bottlenecks to the right stack layer, and iterate on CPU at 0 hardware-action budget via `ptobench-toolchain` (`compile`, `lock-ir`, `checkout`, `diff`, `build`, `status`) before spending `ptobench evaluate .`.
After changing source or settings, use `ptobench evaluate .` to check correctness and clean latency.
The `ptobench` command is available on PATH and operates on this Session's registered workspace.
{instructions}
Hardware-action budget: {record['budget']['max_hardware_actions']} accepted `ptobench evaluate` or `ptobench profile` actions,
shared by all workspaces and Agent conversations in this Bench Session. A failed
or interrupted accepted action still consumes one; Fork does not consume it.
Stop when `remaining_hardware_actions` reaches 0; the Launcher ends the optimization run after the current action completes, and all further
Evaluate, Profile and Fork requests are rejected.
Stop when you are finished. No special final message is required.

Read-only optimization reference: `{wiki_index}`. Read or search it as needed.
Perfetto analysis reference: `{perfetto_guide}`. Before your first Candidate edit, read it
and decide whether Runtime timing can distinguish the task. When Runtime timing can
distinguish the task and this Session has a valid completed combined Profile, make one
concise first pass:
call `perfetto_query` for schema/event discovery and a bounded measurement, then call
`render_swimlane` for an overview of the same Profile and scope and use Pi's native
`read` on the returned PNG. If Runtime timing can distinguish the task, no completed
Profile exists, and a Profile action is permitted by the Session budget, run
`ptobench profile .` once before edits, then make that pass. If the task is better
answered by Compiler, PMU, dependency, or source files,
skip Perfetto and use the relevant original artifacts. If profiling is not permitted or
required Runtime inputs are missing/corrupt, record that reason and continue with
available evidence. Retry a failed query or renderer step once; if it still fails,
record the unavailable evidence path and continue using available raw artifacts. Do not repeat a
successful overview or broad query without a new question; use a focused query or image
only when it answers a specific follow-up.

The Mode provides exactly two read-only tools: `perfetto_query` executes one bounded
PerfettoSQL statement, and `render_swimlane` creates a PNG from the same converted Trace.
For an exact lane view, include `slice.track_id` in the query and pass its decimal value
in `track_ids`; a `highlight_sql` result containing `track_id` selects those IDs
automatically. Check `track_ui_mapping` before describing a selected lane as visible.
When either tool returns `status: "scope_required"`, use the returned catalog to choose
an explicit `trace_scope`; never select the first opaque scope or infer rank/device from
file order. Keep each scope's evidence separate unless the Profile proves a shared clock.
Carry the returned Profile event ID and trace scope from the query into the render; verify
both replies also have the same Trace SHA-256 before combining their evidence. SQL
timestamps are nanoseconds: pass a query-selected absolute window as `start_ns` and
`end_ns` when focusing the render. Read the actual displayed-range metadata and inspect
the returned PNG with Pi's native `read` before relying on visual details. These tools
reuse Profile data and never collect hardware data, modify Profiles, or establish a
root cause from a timeline gap.

The original combined Profile remains available through ordinary workspace tools.
Consult raw Compiler, Runtime, PMU and other artifacts when relevant; converted trace
tables represent only recorded Runtime swimlane data and do not include all Profile
components. Do not edit Candidate files until a useful first-pass query, overview render
and image read have completed, you have a concrete reason to skip Perfetto, or one of the
documented failure/data-gap reasons applies.
For every meaningful observation, record the measured source and scope, the hypothesis it
supports, the next test, and the outcome. Use Perfetto for Runtime timing questions;
route compiler, PMU, dependency, and source questions to their original artifacts.
Profile and Evaluate consume hardware-action budget; query, render, and image read do not
consume hardware actions. The public Launcher may close the Session when the allowance
reaches zero, so if read-only analysis must follow a Profile, keep an action slot unused
instead of assuming tools will work after closure. Distinguish the baseline Profile
Candidate digest from any later Candidate and request a new Profile only when the
hypothesis requires current Runtime evidence and the Session permits it.
'''
