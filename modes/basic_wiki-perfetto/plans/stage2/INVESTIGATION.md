# Stage 2 investigation: Pi tool uptake and Perfetto Skill integration

Checked 2026-11-20. This is a read-only diagnosis for Stage 2; no code or run artifacts were changed during the investigation.

## Why the pilot Agent did not call the Perfetto tools

The completed treatment Session was `20261120T045524Z_444f8d147e01` on `deepseek_v4.sparse_attn_flash`, using Pi 1.5.2, `deepseek-flash`, and high reasoning. Its registration record is complete: both `perfetto_query` and `render_swimlane` are listed as active. Nevertheless, the Session has zero Perfetto Broker requests. The native Pi log contains 55 tool calls, all to `bash`, `read`, or `edit`; there is no Perfetto tool call and no read of a rendered trace image. The archived evidence is in [`runs/.../method/perfetto_registration.json`](../../../../runs/basic_wiki_perfetto_pilot_perfetto/deepseek_v4.sparse_attn_flash/20261120T045524Z_444f8d147e01/method/perfetto_registration.json), [`agent/native/`](../../../../runs/basic_wiki_perfetto_pilot_perfetto/deepseek_v4.sparse_attn_flash/20261120T045524Z_444f8d147e01/agent/native), and the earlier [Task 9 pilot report](../../reports/acceptance/task9_pilot.md).

The evidence points to tool selection and Skill delivery, not a broken Broker:

- The prompt and `instructions.md` describe analysis as optional, tell the Agent to use the tools only when they might help, and explicitly allow skipping them. The general coding/evaluation instructions precede the Perfetto flow.
- The Mode freezes the two Perfetto Markdown files into `.mode_resources/perfetto/` and points the Agent at them. It does not pass a native Pi `--skill` argument. Pi 1.5.2 supports `--skill <path>`; the current Mode does not use it.
- The Agent did read the visible `SKILL.md`, then ran `ptobench profile .` and spent most of its investigation using Bash to inspect `.benchmark_outputs/combined` swimlane JSON, PMU CSV and build reports. It preferred direct workspace exploration over the dedicated bounded query and renderer.
- The Profile/Evaluate hardware budget was 2; the completed Session used one Profile and one Evaluate. Perfetto tool calls themselves do not use hardware actions, so the budget is not a demonstrated technical blocker, although the prompt should make this distinction clear.
- Registration proves Pi's extension reported both tools active. It does not, by itself, prove that the selected Provider received their schemas or that the model could successfully choose them. The prior real run never tested that end-to-end path.

So the shortest explanation is: **the tools were available, but the Mode made them optional, did not load the guide as a native Pi Skill, and left raw profiling files easy to inspect with Bash.** The next test must verify a real model tool call and Broker result, not just registration.

## Why the Perfetto AI Skill is not yet fully adapted

The current Agent-visible bundle contains only `knowledge/perfetto/SKILL.md` and one `references/pypto-workflow.md`. The upstream audit inventories 57 official Skill files, but it records many capabilities only as design ideas and explicitly says the Mode retained method summaries rather than vendoring the upstream Skill. This is a useful starting adaptation, not a comprehensive Skill integration.

The current guide covers PyPTO Profile intake, basic `slice`/`track` SQL, one Trace Processor session, overview/zoom, and evidence limits. It does not yet provide an Agent-ready, broad PerfettoSQL/Trace Processor reference and a routed family of verified PyPTO workflows. The shipped query tool accepts a bounded safe subset (`SELECT`, `WITH`, packaged `INCLUDE PERFETTO MODULE`, and session-local `CREATE PERFETTO TABLE`); its useful capabilities and exclusions need to be mapped against the official Skill rather than left implicit.

The adaptation must be complete in coverage but selective in content: retain applicable generic Perfetto query and Trace Processor methods; remove Android, Linux CPU scheduling, NVIDIA/CUDA and other workflows whose data is absent; add PyPTO-specific guidance only where actual Profile artifacts, converter output, event schema, collection level, and clock behavior support it. PMU CSV, compiler reports, and raw Profile artifacts are not automatically tables in the converted Trace Processor database.

## Recommended Stage 2 outcome

1. Load a Mode-local Perfetto Skill through Pi's verified native Skill mechanism.
2. Make this Mode's first Profile workflow explicit: for a valid Profile, the Agent runs a bounded SQL query, renders an overview from the same trace, and uses Pi `read` before its first Candidate edit. Allow only recorded, testable reasons to skip a Perfetto step.
3. Preserve the Agent's existing read access to the complete combined Profile. Perfetto SQL and images cover converted Runtime swimlane evidence, while Compiler, PMU, and other original artifacts remain available through the normal workspace/read tools.
4. Connect SQL and images through matching Profile, scope, and converted-Trace hash; pass query-selected time ranges and optional SQL Debug Slice Track data into the renderer, then verify observations with SQL.
5. Build a complete disposition matrix for the pinned official Skill, keep applicable generic PerfettoSQL/Trace Processor methods, and add only verified PyPTO-specific workflows.
6. Test registration, model-issued calls, Broker success, image reading, and evidence use separately. After offline gates pass, run one bounded NPU-backed Agent Session; allow one evidence-justified retry if needed.

The Stage 2 plan and task checklist define the implementation and acceptance gates. The real-device Agent test is explicitly included because the user authorized NPU testing; it was not run during this planning investigation.
