---
name: pypto-perfetto
description: Analyze a combined PyPTO Profile's converted Runtime swimlane trace with bounded PerfettoSQL and the official Perfetto timeline UI when Runtime timing can inform the task.
---

# PyPTO Perfetto analysis

Use this Mode-local, read-only path to inspect timed Runtime events. Read the
PyPTO workflow reference before using the tools, and read the SQL reference when
you need query patterns or Trace Processor details:

- [PyPTO workflow](references/pypto-workflow.md)
- [PerfettoSQL and Trace Processor](references/perfetto-sql.md)

Before the first Candidate edit, decide whether Runtime timing can distinguish the
task. For a relevant Runtime question with a valid completed combined Profile, make
one concise first pass:

1. Call `perfetto_query` to discover the available tables/events and measure a
   bounded event set or time window.
2. Call `render_swimlane` for an overview from the same Profile event and trace
   scope. Compare `profile_event_id`, `trace_scope`, and `trace_sha256` in both
   results before treating them as one evidence set.
3. Use Pi's native `read` on the returned PNG. Consult its metadata for the
   requested and actual displayed ranges; a screenshot path alone is not image
   evidence. For a label-readable focus, prefer at most five target slices, include
   `track_id` and pass its decimal ID through `track_ids`, and use a tight time
   window around the target. If labels remain clipped at 1280×720, request
   `viewport_width: 1920` and `viewport_height: 1080` and inspect the returned image.

If Pi reports an inline-image size-limit error, record visual inspection as unavailable
and do not retry or render the same view again. For another transient read error, retry
the exact PNG path once only; after a second failure, continue with SQL and sidecar
evidence and do not describe pixels the model did not receive.

For an exact lane selection, include `slice.track_id` in the query and pass its
decimal string in `track_ids`. A `highlight_sql` result that includes `track_id`
selects those IDs automatically. Check `track_ui_mapping`: it reports the matching
UI track ID, URI, full path, expanded state, and whether the row is within the
screenshot viewport. This also disambiguates SQL tracks that share a display name.

If Runtime timing can help and this Session has no completed combined Profile and its
action budget permits profiling, run `ptobench profile .` once before editing and then
complete the pass. If Compiler, PMU, dependency, or source artifacts better answer the
task, skip Perfetto and use those originals. If profiling is
unavailable, the required Runtime input is missing or corrupt, no relevant timed
records exist, or a tool still fails after one bounded retry, record the specific
limitation and continue with whatever other Profile evidence remains available. Do not
repeat a successful overview or broad query without a new question. A tool call or
timeline gap does not prove a cause.

The converted Trace represents only recorded Runtime swimlane data. Keep the
original combined Profile readable through ordinary workspace tools; use its
Compiler reports, raw Runtime artifacts, PMU CSVs, `deps.json`, and other files
for the questions those sources actually answer. These files are not
automatically represented as Trace Processor tables, and trace conversion does
not reconstruct information absent from its input. See the workflow reference
for the source map and verified PyPTO details.

Profile and Evaluate consume hardware-action budget; SQL, rendering, and image reads
do not consume hardware actions. The public Launcher may close the Session when the
allowance reaches zero, so leave one action slot unused if read-only analysis must follow
a Profile.
