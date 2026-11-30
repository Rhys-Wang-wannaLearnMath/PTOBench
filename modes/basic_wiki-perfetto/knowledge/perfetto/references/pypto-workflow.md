# PyPTO Profile and query workflow

## Profile and scope intake

Use only a completed combined Profile in the current Session. Create one with `ptobench profile .` only when it is useful and the Session budget permits it; analysis tools never create one. The Profile reader verifies the event, Candidate digest, artifact index and protected hashes. Do not pass filesystem paths as artifact authority.

Each indexed `chip_swimlane_records.json` becomes one trace scope. A Profile with more than one scope requires an explicit `trace_scope`; keep those timelines separate unless trace metadata proves a shared clock. Converter input and cache identity are tied to the Profile, Candidate digest, scope and indexed input hashes.

## Trace inventory and querying

Discover the actual schema first:

```sql
SELECT name FROM perfetto_tables LIMIT 100;
SELECT * FROM slice LIMIT 0;
SELECT * FROM track LIMIT 0;
```

In the verified archived Profile, `slice` includes `ts`, `dur`, `track_id`, `category`, and `name`; `track` includes `id`, `name`, `type`, and `parent_id`. These are sample observations, not promises for every Profile. The converted Chrome Trace uses microseconds; Trace Processor exposes `slice.ts` and `slice.dur` in nanoseconds. Check actual rows and metadata for each selected Profile.

Start with narrow, bounded queries. For example, after checking the columns:

```sql
SELECT ts, dur, track_id, category, name
FROM slice
WHERE dur > 0
ORDER BY ts
LIMIT 100;
```

Join `slice.track_id` to `track.id` only after discovering the track schema; track names can be null, so retain the numeric track ID as a label fallback. Use `INCLUDE PERFETTO MODULE ...` only for packaged modules verified by Trace Processor. A `CREATE PERFETTO TABLE name AS SELECT ...` is session-local and bounded to 100,001 input rows; it is discarded when the Broker closes or the selected scope changes.

## Whole-run, lane, and window analysis

Count and group events before requesting raw rows. For wall-clock activity, reason about merged intervals: summed slice durations can exceed elapsed time when tasks overlap. A visible interval gap is an observation only. The selected Profile may not contain the dependency, scheduler, counter or phase data needed to explain it.

The query receipt's `observed_window_ns` is derived from returned rows only.
Negative, missing, or invalid durations are treated as points at `ts` and
reported in `observed_window_warnings`; fractional or non-finite nanosecond
values outside signed 64-bit nanoseconds are rejected rather than truncated,
while finite decimal spellings of in-range integer nanoseconds remain exact.
An overflowing `ts + dur` endpoint is reported as a point at `ts`. Query an
explicit effective duration when open slices should extend to `trace_end()`.

Call `render_swimlane` with the selected Profile and scope to create an overview, then inspect its `image_path` with Pi's native `read`. To focus a range, query absolute `slice.ts`/`slice.dur` values in nanoseconds and pass the selected start and end as `start_ns` and `end_ns`. The adapter converts nanoseconds to the official UI's absolute trace-time seconds and sets `viewPercentage` to `1`. Metadata records the requested range and the actual displayed range, read through Perfetto's built-in “Copy selected time window to clipboard” command in the UI command palette. If the command or clipboard readback fails, the actual range is marked unavailable. Perfetto can add padding when clamping a request outside trace bounds, so use the returned range as-is. The renderer returns up to 1,000 track identities with ID, display name and source, type, parent, thread/process metadata, and same-name count. Unique exact or single approximate name matches are resolved to SQL track IDs before selection; duplicate exact names remain ambiguous. Pass a decimal SQL `track_id` in `track_ids` to select it exactly or disambiguate duplicate names. If `highlight_sql` returns `track_id`, the renderer selects those IDs automatically. `track_ui_mapping` maps each SQL ID to the pinned UI track ID, URI, full path, expanded state and viewport visibility; use it to verify a lane is in the screenshot. The optional `highlight_sql` must be a bounded read-only SELECT with a final `LIMIT` from 1 to 1000 and columns named `ts`, `dur`, and `name`; an additional `track_id` column enables exact lane mapping.

Both tools return the Profile event ID, trace scope and converted Trace SHA-256. The screenshot uses the exact immutable Chrome Trace JSON that `perfetto_query` uses, but the official browser UI and Trace Processor parse it in separate processes. Verify these identities before combining SQL rows and visible blocks. Reuse the cached Trace Processor session for query iterations; zooms and screenshots do not create a new Profile or Evaluate event. Rendered PNG and sidecar files are capped at 128 files or 64 MiB per workspace; when either cap is reached, rendering fails with a cleanup instruction and keeps existing files. Remove only Mode-generated files that are no longer being read.

For dependency or scheduler analysis, first find the relevant event names, tracks and collection level in the selected Profile. Do not infer a dependency edge from temporal proximity. Missing higher-level events cannot be reconstructed by conversion or SQL.

## Evidence and optimization loop

Record the exact Profile event ID, scope, time window, SQL/query digest, columns, returned rows and truncation state. Keep observations, hypotheses and missing evidence separate. The tools are read-only and do not prove a root cause. Make any code or tuning change in Candidate, then use `ptobench evaluate .` to check correctness and clean latency.

This guide adapts the modular routing, schema discovery, warm-session reuse, iterative query and evidence-reporting methods in the pinned [Perfetto AI Skill audit](../../../planning/perfetto_skill_audit.md). Android, Linux scheduler and NVIDIA/GPU tables, counters and conclusions are outside this PyPTO workflow.
