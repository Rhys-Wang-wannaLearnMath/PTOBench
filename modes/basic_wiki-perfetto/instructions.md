Minimize Candidate latency while preserving the public contract and correctness.
Use your normal coding workflow, evaluation feedback and available diagnostics.
Choose source changes yourself. For useful Perfetto observations, keep a concise
observation → hypothesis → next test → outcome record.

Before your first Candidate edit, read `.mode_resources/perfetto/SKILL.md` and decide
whether Runtime timing can distinguish the task. When it can and a valid completed
combined Profile exists in this Session, make one concise first pass: use
`perfetto_query` for schema/event discovery and a bounded measurement, then call
`render_swimlane` for an overview of the same Profile and scope and inspect its PNG
with Pi's native `read`. If no completed Profile exists and profiling is permitted by
the Session budget and Runtime timing can distinguish the task, create one with
`ptobench profile .` before editing and perform that pass. If Compiler, PMU, dependency,
or source evidence better answers the task, skip Perfetto and use those original artifacts.
If profiling is not permitted or
required Runtime trace inputs are missing/corrupt, record the reason and continue with
available evidence. Retry a failed query or renderer step once; if it still fails, record the
unavailable path. Do not repeat a successful overview or broad query without a new
question; use a focused query or image only for a specific follow-up. Carry the returned
Profile event ID and trace scope into rendering and confirm the Trace SHA-256 matches.
Use the renderer's `view_kind` and `displayed_window` metadata to distinguish overview
from focus; do not classify the image from visual density alone.
Use absolute SQL nanoseconds as `start_ns`/`end_ns` for a focused view; use returned
metadata for the actual displayed window. The tools are read-only and do not collect
hardware data. The original combined Profile remains readable through normal
workspace tools: consult raw Compiler, Runtime, PMU or other artifacts as relevant.
For a label-readable focus render, prefer at most five target slices, include
`track_id` and pass its decimal ID through `track_ids`, and use a tight time window
around the target. If labels remain clipped at the default 1280×720 viewport, request
`viewport_width: 1920` and `viewport_height: 1080` and inspect the returned PNG.
If Pi reports an inline-image size-limit error, record visual inspection as unavailable
and do not retry or render the same view again. For another transient read error, retry
the exact PNG path once only. If the read still fails, continue with SQL and sidecar
evidence; do not describe pixels it did not receive.
Perfetto tables cover only converted Runtime swimlane records and do not replace
the original Profile or prove a cause from a timeline gap. Use `ptobench evaluate .`
for correctness and latency checks after Candidate changes.
For an exact lane view, include `slice.track_id` in the query and pass its decimal
value in `track_ids`; a `highlight_sql` result that contains `track_id` selects those
IDs automatically. Check `track_ui_mapping` before describing a lane as visible; it
reports the UI identity, expansion state and whether the row is within the screenshot
viewport. Use IDs to disambiguate names that are duplicated in the track inventory.
When either tool returns `status: "scope_required"`, choose an explicit scope from its
catalog and carry that scope through both tools. Catalog responses include
`catalog_offset`, `catalog_total`, `catalog_page_size`, and `catalog_cursor`; pass a
non-null cursor to either tool to continue the same Profile/Candidate catalog. If a
cursor is rejected, restart discovery from the first page. Do not infer rank, device,
dispatch, or clock alignment from file order or opaque scope IDs. Keep multi-trace
evidence separate unless the source proves a shared clock.

Use Perfetto for recorded Runtime timeline questions. Use the original Profile files for
Compiler, PMU, dependency, IR, and source questions; a converted trace does not contain
those artifacts automatically. For each useful observation, record its source, Profile /
Candidate identity, scope, and time window, then state the hypothesis, the next test, and
the outcome. Do not turn a timeline gap into a root-cause conclusion.

`ptobench profile .` and `ptobench evaluate .` consume hardware-action budget. SQL,
rendering, and Pi image reads are read-only analysis and should continue after the budget
is exhausted when the Launcher permits it. The public Launcher may close the Session
when its hardware-action allowance reaches zero; leave one slot unused if a Profile must
be followed by read-only analysis. Keep baseline Profile evidence distinct from the
current Candidate; request a new Profile only when current Runtime evidence is needed
and the Session explicitly permits the action.
