# PerfettoSQL and Trace Processor

This reference covers the pinned local Trace Processor v59.1 through the Mode's
`perfetto_query` tool. It does not install or start an arbitrary processor: the
Broker validates and converts one Profile scope, then reuses its network-isolated
Trace Processor session for follow-up queries.

## Discover before assuming

Start with table and schema inventory. The available built-in Perfetto tables
are not evidence that a source was collected; inspect rows and the selected
Profile's actual event names and tracks.

```sql
SELECT name FROM perfetto_tables ORDER BY name LIMIT 100
```

```sql
SELECT * FROM slice LIMIT 0
```

```sql
SELECT * FROM track LIMIT 0
```

Search the pinned standard library by object name before depending on a helper;
an available Android or Linux module is not proof that its tables contain data
in a PyPTO trace.

```sql
SELECT qualified_name, object_type, short_description
FROM __intrinsic_stdlib_objects
WHERE exposed = 1 AND regexp('intervals', qualified_name, 'i')
LIMIT 20
```

For the archived PyPTO Profile used to verify this reference, `slice` had
`ts`, `dur`, `track_id`, `category`, `name`, `depth`, `parent_id`, and
`arg_set_id`; `track` had `id`, `name`, `type`, and `parent_id`. Those columns
are observed for that Profile, not a promise for every capture.

If a selected trace contains an open slice (`dur = -1`), Perfetto's trace end
can provide an effective duration. The archived Chrome Trace example did not
contain open slices.

```sql
SELECT id, ts, dur,
       CASE WHEN dur = -1 THEN trace_end() - ts ELSE dur END AS effective_dur
FROM slice
WHERE dur = -1
LIMIT 50
```

The query receipt derives its observed window from returned `ts`/`dur` values.
Rows with a negative, null, or invalid duration contribute their timestamp as
a point and are counted in `observed_window_warnings`; this avoids reporting an
open slice as ending before it starts. Use an explicit effective-duration
expression such as the query above when the trace end is appropriate. Invalid
timestamps and fractional/non-finite/out-of-range nanosecond values are
excluded from the derived window and counted as warnings; finite decimal
spellings of signed 64-bit integer nanoseconds remain exact. A `ts + dur`
endpoint outside that range is reported as `window_overflow` and contributes
only its timestamp. The
window describes returned rows only, so a limited or truncated result is not a
whole-trace extent.

## Bounded selection, aggregates, and time windows

`perfetto_query` accepts one statement per call: `SELECT`, read-only `WITH ...
SELECT`, packaged `INCLUDE PERFETTO MODULE`, or `CREATE PERFETTO TABLE ... AS
SELECT`. SQL text is limited to 64 KiB. Results default to 100 rows and can be
raised to at most 1,000 rows; serialized output is capped at 32 KiB. Analysis
tables are session-local and limited to 100,000 input rows. Mutations,
multi-statement input, arbitrary SQL files, and external module paths are not
available. Prefer a narrow aggregate or time window to requesting a large trace.

```sql
SELECT category, COUNT(*) AS slices, MIN(ts) AS first_ns,
       MAX(ts + dur) AS last_ns
FROM slice
WHERE dur > 0
GROUP BY category
ORDER BY slices DESC
LIMIT 20
```

PerfettoSQL `slice.ts` and `slice.dur` are nanoseconds. The PyPTO converter
serializes Chrome Trace timestamps in microseconds; Trace Processor normalizes
them to nanoseconds. The verified archive's `ts=0.0,dur=5.4` microsecond event
appeared as `ts=0,dur=5400` ns. Treat these as timestamps relative to the
selected trace's origin; do not join different scopes by time unless their
clock relationship is established separately.

This overlap predicate selects slices that touch a half-open absolute window,
including slices that began before it:

```sql
SELECT name, ts, dur
FROM slice
WHERE dur > 0 AND ts < 700000 AND ts + dur > 200000
ORDER BY ts
LIMIT 50
```

To intersect two recorded interval sets, use an explicit half-open overlap
join. This returns the actual intersection interval in nanoseconds and keeps
each side's event name for reporting.

```sql
WITH left_intervals AS (
  SELECT id, ts, dur, name
  FROM slice
  WHERE dur > 0 AND category = 'orchestrator'
  LIMIT 100
), right_intervals AS (
  SELECT id, ts, dur, name
  FROM slice
  WHERE dur > 0 AND category = 'scheduler'
  LIMIT 100
)
SELECT l.id AS left_id, r.id AS right_id,
       MAX(l.ts, r.ts) AS overlap_ts,
       MIN(l.ts + l.dur, r.ts + r.dur) - MAX(l.ts, r.ts) AS overlap_dur,
       l.name AS left_name, r.name AS right_name
FROM left_intervals AS l
JOIN right_intervals AS r
  ON l.ts < r.ts + r.dur AND r.ts < l.ts + l.dur
WHERE MIN(l.ts + l.dur, r.ts + r.dur) > MAX(l.ts, r.ts)
ORDER BY overlap_ts
LIMIT 100
```

The category names are a filter example, not a schema promise. If either set
is empty, inspect `slice.category` and select observed categories. The packaged
`intervals.intersect` module is also available after its macro signature is
discovered on the warm session; the explicit join is the portable fallback for
this bounded Broker.

Summed slice durations are not elapsed wall time when slices overlap. To
estimate active concurrency, turn each positive-duration slice into start/end
edges and take a running sum. Ties are ordered so an end edge is applied before
a start edge at the same timestamp; choose and document tie semantics when
reporting concurrency at boundaries.

```sql
WITH edges AS (
  SELECT ts AS t, 1 AS delta FROM slice WHERE dur > 0
  UNION ALL
  SELECT ts + dur AS t, -1 AS delta FROM slice WHERE dur > 0
), active AS (
  SELECT t, SUM(delta) OVER (
    ORDER BY t, delta ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS concurrent_slices
  FROM edges
)
SELECT t AS timestamp_ns, concurrent_slices
FROM active
ORDER BY t
LIMIT 100
```

`row_limit` still bounds returned rows even when a query contains a larger
`LIMIT`. For full-window occupancy, aggregate edges into time buckets or use a
verified interval module rather than interpreting a truncated edge list as the
whole trace.

Counters are a separate trace source. Discover the counter schema and join its
numeric `track_id` to `counter_track` before assigning a unit or meaning. The
archived PyPTO trace contains queue-depth-like `json_counter` tracks; those
values are observations from the selected capture, not PMU data.

```sql
SELECT c.ts, c.value, c.track_id, ct.name AS counter_name, ct.unit
FROM counter AS c
LEFT JOIN counter_track AS ct ON ct.id = c.track_id
WHERE c.ts >= 200000 AND c.ts < 700000
ORDER BY c.ts, c.track_id
LIMIT 50
```

Do not call a counter a PMU metric unless the raw PMU CSV identifies it. The
converted trace can contain counters while the Profile's PMU artifact remains
the source of compiler/runtime hardware-counter facts.

## Tracks, arguments, nesting, and flows

Join tracks through `slice.track_id = track.id`. Some imported PyPTO track
names are null in Trace Processor; retain the numeric ID and inspect the
official rendered swimlane when labels matter.

```sql
SELECT s.ts, s.dur, s.category, s.name, s.track_id,
       t.name AS track_name, t.type AS track_type
FROM slice AS s
JOIN track AS t ON t.id = s.track_id
WHERE s.dur > 0
ORDER BY s.ts
LIMIT 50
```

Arguments are separate rows in `args`. Join on `arg_set_id`; query actual keys
before interpreting them. In the archived PyPTO trace, examples included
`args.phase`, `args.submit_idx`, `args.task_id`, and `args.event-hint`.

```sql
SELECT s.ts, s.name, a.flat_key, a.display_value
FROM slice AS s
JOIN args AS a ON a.arg_set_id = s.arg_set_id
WHERE s.arg_set_id IS NOT NULL
ORDER BY s.ts
LIMIT 50
```

`EXTRACT_ARG` is a concise alternative when only a few known keys are needed:

```sql
SELECT s.ts, s.name, EXTRACT_ARG(s.arg_set_id, 'args.phase') AS phase
FROM slice AS s
WHERE s.arg_set_id IS NOT NULL
ORDER BY s.ts
LIMIT 50
```

Use `slice.parent_id` only when actual rows link to parents. The archived PyPTO
trace had no parent-child slice links, so this count query returns zero there;
that is a data observation, not proof that the source computation had no
hierarchy.

```sql
SELECT COUNT(*) AS parent_child_edges
FROM slice AS child
JOIN slice AS parent ON parent.id = child.parent_id
```

Parent/child relationships exist only when `slice.parent_id` links recorded
rows. Flow edges exist only when `flow` contains them; `deps.json` is a distinct
Profile artifact and does not guarantee that every dependency appears as a
trace flow. Query both endpoints before describing a flow:

```sql
SELECT f.trace_id, o.name AS slice_out, i.name AS slice_in,
       o.ts AS out_ns, i.ts AS in_ns
FROM flow AS f
JOIN slice AS o ON o.id = f.slice_out
JOIN slice AS i ON i.id = f.slice_in
ORDER BY o.ts
LIMIT 50
```

An empty result means this trace query found no such rows; it does not prove
that the underlying work had no dependencies.

## Modules and session-local analysis tables

Packaged standard-library modules are supported by the pinned processor. Check
the module on the selected warm session before relying on its functions. The
following module-load statement is verified on the archived trace:

```sql
INCLUDE PERFETTO MODULE intervals.intersect
```

`CREATE PERFETTO TABLE` is available for a small reusable intermediate result
inside the current Profile/scope's warm session. It disappears when the Broker
closes that session or switches scopes. Use a fresh name and keep the source
query bounded:

```sql
CREATE PERFETTO TABLE pypto_window_slices AS
SELECT ts, dur, track_id, name
FROM slice
WHERE dur > 0 AND ts < 700000 AND ts + dur > 200000
ORDER BY ts
LIMIT 1000
```

```sql
SELECT track_id, COUNT(*) AS slices, SUM(dur) AS summed_slice_ns
FROM pypto_window_slices
GROUP BY track_id
ORDER BY slices DESC
LIMIT 32
```

The sum is summed slice time, not wall-clock device occupancy. The Broker
limits table creation to 100,000 input rows and returns a row count rather than
the whole table.

## Query to image

Use the measured `ts`/`dur` from SQL as absolute nanoseconds for
`render_swimlane.start_ns` and `end_ns`. Pass the same Profile event ID and
trace scope. Optional `highlight_sql` is a bounded read-only SELECT returning
`ts`, `dur`, and `name`, with a final `LIMIT` from 1 to 1,000; it draws Perfetto's
SQL Debug Slice Track. Compare the image's returned Trace SHA-256 and identity
fields to the query, inspect the PNG with Pi `read`, and report the displayed
window from its metadata. UI padding or clamping can make the displayed window
differ from the requested range.

PerfettoSQL can summarize only rows present in the converted Runtime trace.
Compiler reports, PMU CSVs, `deps.json`, and other original Profile artifacts
remain separate evidence sources.

The Broker is deliberately narrower than a local Trace Processor shell:
queries are one read-only statement, SQL text is at most 64 KiB, returned rows
and serialized bytes are bounded, and analysis tables are session-local. It
does not allow writes, multiple statements, arbitrary SQL files, external
module paths, network access, or unbounded result streaming. A rejected or
failed query is an unavailable evidence path; it is not a successful empty
result and must be recorded as such.

When Trace Processor rejects SQL, the tool returns its bounded diagnostic so
unknown table/column errors can be corrected. Discover the selected trace's
schema with `perfetto_tables` and `SELECT * FROM table LIMIT 0`, then retry the
corrected query once. Query syntax/schema failures keep the warm session; a
query timeout discards it, so treat that as an unavailable query and use a
narrower query at most once if the Mode remains available.
