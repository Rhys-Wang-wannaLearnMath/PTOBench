# Stage 3 任务清单

本清单对应 [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md)。设计依据见 [`INVESTIGATION.md`](INVESTIGATION.md)，详细输入和测试覆盖见 [`TEST_MATRIX.md`](TEST_MATRIX.md)。

**当前状态：Stage 3 首轮代码改进、Formal 60 / Held-out 15 全量 CPU replay 与 75-Case DeepSeek native visual read 已完成；本轮完整 Mode-local suite 为 138 passed。单 scope、Held-out 四 scope、Formal 八 scope 的 DeepSeek uptake 均有 live 记录；75/75 PNG 的原生像素、PNG、renderer 和 sidecar hash 一致。新增 read-only Finish smoke 完成 1 Profile、4 次成功 query/render、原生 PNG read、未修改 Candidate 的 Evaluate（1222.219 us）和独立 Finish（1220.5495 us）。仍未解决的是 hardware budget 耗尽后同一 Session 的只读续行；Launcher 会关闭探索 Agent。DeepSeek Basic/Perfetto 配对尝试中 Basic control 两次 Evaluate 都 correctness fail，未启动 treatment，因此没有有效性能对照；不报告性能收益或工具归因。详细数据见 `reports/acceptance/stage3/visual_case_corpus_deepseek_read.md`、`deepseek_eight_scope_read_20261125T090826Z.md` 与 `deepseek_readonly_finish_20261125T105116Z.md`。

## Phase 0 — 建立真实输入和问题基线

- [x] **Task 1 — 审计 canonical Profile 与 Stage 2 行为**：盘点 Formal 60 / Held-out 15 的身份、原始 trace 数、设备/dispatch 元数据、原始产物 hash、当前可读性与转换状态；分类 Stage 2 成功与多 trace 失败调用。历史 Held-out 多 scope 的精确 request/result 归档见 [`stage2_multiscope_failure_archive.md`](../../reports/acceptance/stage3/stage2_multiscope_failure_archive.md)，并已写入 `trace_catalog_audit.json` 的 `stage2_evidence`。
- [x] 生成 `reports/acceptance/stage3/trace_catalog_audit.json` 和 `reports/acceptance/stage3/profile_coverage.md`；由权威索引重算 60 Formal/203、15 Held-out/24 swimlane record。
- [x] 记录 Stage 2 工具调用、Broker 成功、PNG 读取、候选决策和硬件动作的分层证据引用，不把调用成功当作工具效果证据。

## Phase 1 — 改进 trace 发现与 SQL

- [x] **Task 2 — 共享 Trace Catalog 与 scope 发现**：query 与 renderer 复用 `TraceService.catalog()` 的 scope 身份/输入 hash/标签来源/转换状态；多 trace 未指定 scope 时返回 `scope_required` catalog，不让 Agent 猜 opaque ID。Catalog 按 8 scopes 分页；Profile event、Case、Candidate digest 和输入内容变化会拒绝旧 cursor 并返回第一页。服务/query/renderer/schema 回归及 Formal 60 / Held-out 15 离线回放记录在 [`implementation_audit.md`](../../reports/acceptance/stage3/implementation_audit.md)。
- [x] **Task 3 — PyPTO SQL 适配**：以真实 Schema 验证表/列/事件发现、按事件/track 分组、duration 分布、时间窗、明细、flow/dependency 查询边界和 scope 独立摘要。18 个 cookbook 示例在 5 个真实 Profile 的显式 scope 上执行 90 次；边界和限制见 [`sql_cookbook_validation.md`](../../reports/acceptance/stage3/sql_cookbook_validation.md)。
- [x] Query 的 observed window 对 `dur < 0`、NULL/非法 duration、非法 timestamp、非整数/超界 ns 与结束时间溢出返回 warning 计数；未知时长只按 `ts` 作为点处理，结果保持在有符号 64 位范围内。合成回归先失败后通过，真实 Trace Processor CSV 集成回归覆盖 fractional、整数值浮点时间字段和 overflow endpoint；64 位边界回归验证溢出窗口不会越界。全量 Formal/Held-out replay 记录在 [`current_digest_full_replay.json`](../../reports/acceptance/stage3/current_digest_full_replay.json)。
- [x] Agent SQL cookbook 的 18 个示例在 5 个代表 Profile 的显式 scope 上全部执行（90 查询）；含单 scope、2/8 trace、2 device/4 trace 和 Held-out 4 device/4 trace。该检查证明样例语法/字段在这些 scope 可执行，不证明每种表在 227 个 scope 都有数据。
- [x] Trace Processor SQL 错误保留最多 1,000 字符诊断；真实 Profile 的未知列查询先失败并指出缺失列，修正后同一 warm scope 查询成功。超时继续按既有行为丢弃 session 并在 Mode-local 回归中验证。
- [x] **Task 4 — SQL 结果和执行效率（首轮结果契约）**：回执区分 empty/ok、row/transport/analysis/result-byte 截断原因，并记录查询耗时与可回算的 `ts`/`dur` 观测窗口；缓存、批量和续页留待成本证据后评估。
- [x] 对 SQL 只读和沙箱边界做回归；重复错误调用可以恢复并且不会循环几十次。归档 Profile 回归覆盖无网络 Bubblewrap、只读 SQL 文件访问拒绝、三次连续 schema 错误后同一 warm session 成功恢复；精确边界回归验证最终 JSON `response_bytes` 含自身字段且不超过上限。若配置上限小于最小响应元数据，则返回明确验证错误，不发出超过上限的回执。

### Checkpoint A — Trace Catalog / SQL

- [x] Single-scope 可自动、安全选择；multi-scope 必须通过清单选定具体 trace。
- [x] 标签可追溯；rank、device、dispatch 未知时不猜测。
- [x] Cookbook SQL 在 pinned Trace Processor 和真实 Fixture 上可重放。
- [x] 结果超限、坏 SQL、schema 变化、超时和无数据都有不同且可行动的反馈。
- [x] 资源耗时、内存、返回字节和 scope 切换有测量记录。当前 digest `ef91d6c9…` 的 Formal 60 / Held-out 15 全量 query/render replay 记录 query/render wall time、SQL elapsed、response bytes 和 200 ms 进程树 RSS 采样；峰值分别为 2,974,212,096 / 2,082,455,552 bytes。RSS 汇总可能重复计入共享页，采样值不是硬上限；CPU 时间仍未记录，详见 [`offline_replay_summary.md`](../../reports/acceptance/stage3/offline_replay_summary.md) 与 [`corpus_resource_replay.json`](../../reports/acceptance/stage3/corpus_resource_replay.json)。归档 scope 切换仍由 session 生命周期测试覆盖。

## Phase 2 — 改进泳道图与双工具协同

- [x] **Task 5 — track 发现/选择（首轮）**：回执提供最多 1,000 条带 ID、名称来源、type、parent、thread/process 和同名数量的 track identity；区分 resolved、approximate、ambiguous、missing 和截断时的 unverified。精确 SQL `track_id` 与 highlight SQL 返回的 ID 会传给 UI bridge；回执和 sidecar 映射至 UI track ID、URI、路径、展开状态与视口可见性。六个真实 scope、五个 Profile 的映射记录见 [`track_mapping_samples.md`](../../reports/acceptance/stage3/track_mapping_samples.md)，其中四条新增样本的完整身份和哈希见 [`track_mapping_corpus` JSON 报告](../../reports/acceptance/stage3/track_mapping_corpus/20261124T145511Z_472ce82e/report.json)。此样本不代表全语料可读性或映射覆盖。
- [x] **Task 6 — overview/focus 与输出资源**：PNG 与 sidecar 有 workspace 限额（128 files / 64 MiB），包括中断留下的临时文件；到限额时拒绝新图，不自动删 Agent 可能正在读取的图。合成测试覆盖文件/字节限额及保留行为，Formal/Held-out 正常渲染已复测。Renderer 回执和 sidecar 明确标记 `view_kind`，focus 可按需使用 1920×1080；默认 1280×720 与输出上限不变。Dense、long-trace、focus、viewport 与分布样本见 [`visual_readability.md`](../../reports/acceptance/stage3/visual_readability.md)、[`visual_long_swa.md`](../../reports/acceptance/stage3/visual_long_swa.md)、[`visual_longest_trace.md`](../../reports/acceptance/stage3/visual_longest_trace.md)、[`visual_viewport_comparison.md`](../../reports/acceptance/stage3/visual_viewport_comparison.md)、[`visual_multiscope_samples.md`](../../reports/acceptance/stage3/visual_multiscope_samples.md)、[`visual_corpus_samples.md`](../../reports/acceptance/stage3/visual_corpus_samples.md) 和 [`visual_distribution_samples.md`](../../reports/acceptance/stage3/visual_distribution_samples.md)。新增对全 75 Case 各选一张已验证 overview 进行 DeepSeek native `read`：75/75 返回像素且 hash 同时匹配 PNG 与 sidecar；样本索引、逐图观察和清晰度限制见 [`visual_case_corpus_deepseek_read.md`](../../reports/acceptance/stage3/visual_case_corpus_deepseek_read.md)、[`visual_case_corpus_deepseek_read.json`](../../reports/acceptance/stage3/visual_case_corpus_deepseek_read.json) 与 [`visual_case_corpus/visual_corpus.json`](../../reports/acceptance/stage3/visual_case_corpus/visual_corpus.json)。按计划 overview 用于整体布局、focus 用于事件核验；overview 标签在很多 Case 中仍不足以精确识别事件，时间/事件身份以 SQL 为准，该限制不构成 Task 6 验收失败；该覆盖不代表每个 Case 的 focus 可读性。
- [x] Image-read fallback 指导已收紧：inline-image size-limit 明确记为 visual unavailable，不重渲染同一视图；其它瞬时读错最多重试同一路径一次，失败后只用 SQL/sidecar，且不声称收到像素。`test_mode.py` 回归覆盖该提示。
- [x] 补充 8 张既有 PNG 的原尺寸本地视觉检查，覆盖长 trace、最长窗口、Formal/Held-out 多 scope、密集 overview/focus 和 1920×1080 overview；逐图 PNG/sidecar hash 均一致。观察记入 [`visual_local_readback.md`](../../reports/acceptance/stage3/visual_local_readback.md)。此检查是本地视觉补充，不计为 Pi native `read`。
- [x] 对当前 uptake Session 的 1280×720 live PNG 做零硬件 fresh-process `read` 诊断；Pi 成功返回轨道和切片观察，证明该 PNG/provider 路径可读。另有 DeepSeek rerun 在原 Agent Session 内成功收到真实 `image/png` block，详见 [`image_read_finish_uptake_deepseek_20261125T054326Z.md`](../../reports/acceptance/stage3/image_read_finish_uptake_deepseek_20261125T054326Z.md)。
- [x] 当前 Mode 配置下的 DeepSeek Held-out 四 scope Session 对四张 overview PNG 均成功完成原生 `read`；收到的 `image/png` 像素哈希与 PNG、renderer 回执和 sidecar 一致，query/render Profile、Candidate、scope、Trace 身份 4/4 匹配。该 Session 支持同一 Case 的多 scope visual uptake，不代表全语料广覆盖可读性。记录见 [`multiscope_uptake_deepseek_20261125T064521Z.md`](../../reports/acceptance/stage3/multiscope_uptake_deepseek_20261125T064521Z.md)。
- [x] 对已有 8-device/8-trace `deepseek_v4.prefill_moe_ep8_demo` 的一个 scope 做了真实视觉 spot check：130 tracks、最繁忙 1 ms 有 2,167 slices；overview/focus 图的身份一致，20ns 短事件虽可在 SQL highlight 定位但 1280×720 下名称不可读。证据见 `reports/acceptance/stage3/visual_readability.md`；报告目录内 31 张不同 PNG、13 个 Case 均已有 Pi native read 记录，但这不覆盖全部 75 个 Case，也不关闭 RSS 验收。
- [x] 检查 Focus 截图的实际可读性：SQL 选中事件标签、SQL highlight 轨道和相邻调度/worker 轨道可辨；时间轴刻度较密，精确时间仍以 SQL 为准。见 `reports/acceptance/stage3/focused_sparse_attn.png` 与 `focused_sparse_attn.json`。
- [x] **Task 7 — SQL→图像→SQL 身份/证据契约（首轮）**：query/render 回执对齐 Profile、完整 Candidate digest、scope、Trace hash；高亮 sidecar 回显 query digest、命中行数、截断状态、requested/displayed window 和轨道命中。真实 SQL `track_id` 到 Perfetto UI 轨道的六 scope 映射及图像哈希见 [`track_mapping_samples.md`](../../reports/acceptance/stage3/track_mapping_samples.md)；六张 SQL track ID 映射 PNG 均通过一次 Pi native `read`，且 PNG/sidecar hash 匹配；观察见 `track_mapping_native_read.json`。

### Checkpoint B — 工具纵向闭环

- [x] SQL 选中的 event 能在同 Profile/scope/hash/window 的 focus image 中定位；requested 与 clipped displayed 窗口、highlight 命中数和截断状态均有记录。
- [x] requested 与 UI displayed window 分开记录，视觉精确数字能通过 SQL 回查；focus SQL 返回事件的 `ts` / `dur` 与可见窗口一致。
- [x] Formal/Held-out 离线回放逐 scope 独立 query/render，227 个 scope 的身份与输入 provenance 均与 Catalog audit 交叉核对；没有合并跨 trace 时间线。
- [x] PMU、Compiler、Runtime、deps、IR 等原始 combined Profile 文件在离线 replay 后仍可读且 hash 不变：按 catalog audit 对 75 个 Profile 的 1,273 个已记录文件逐一重读并核验字节数/SHA-256，共 1,517,978,165 bytes，0 mismatch。见 `reports/acceptance/stage3/offline_replay_summary.md`。

## Phase 3 — 修缮 Mode 的使用和分析

- [x] **Task 8 — Agent 工作流与预算生命周期（指导更新）**：Mode 文案按问题路由 SQL、renderer、Compiler、PMU、源码；引导 observation → hypothesis → test → outcome，区分 baseline/current Candidate 与硬件/只读生命周期。budget=0 的公共 Launcher 依赖仍待专门验收。
- [x] 确认 public Launcher 在 Profile 用尽唯一 hardware slot 后会关闭 Session，SQL/render/read 无法在该 Session 继续；Profile 后预留槽时 query/render/read 调用可以继续。新的 Held-out 多 scope Session 也确认 Evaluate 用尽最后额度后 Launcher 关闭 Agent；Finish 仍作为独立验证完成，关闭后没有只读调用机会。budget=0 启动及额度归零后的只读续行仍未复验，见 [`agent_uptake_readiness.md`](../../reports/acceptance/stage3/agent_uptake_readiness.md) 和 [`multiscope_uptake_session.md`](../../reports/acceptance/stage3/multiscope_uptake_session.md)。
- [x] 首轮 overview/SQL pass 后不机械重复：Prompt、Mode instructions 和 Perfetto Skill 明确只在 Runtime timing 可帮助区分问题时执行一次简短首轮检查，并限制相同问题上的重复 overview/broad query；失败最多一次有界重试，Compiler/PMU/dependency/source 仍走 original artifacts。Prompt 和 instructions 有回归测试。

### Checkpoint C — Mode 集成

- [x] Mode tests 覆盖 prompt、Profile identity、scope/error fallback、read-only access、Candidate/Profile identity、native image read 路径，以及预算为 0 时不 Profile 的指导文案；DeepSeek live rerun 在当前 Mode 配置下收到真实 PNG 像素，见 [`image_read_finish_uptake_deepseek_20261125T054326Z.md`](../../reports/acceptance/stage3/image_read_finish_uptake_deepseek_20261125T054326Z.md)。
- [ ] 验证 hardware budget 恰耗尽后仍可在同一 Agent Session 完成只读分析。现有试验确认 public Launcher 会在额度用尽时关闭探索 Agent；不修改公共 CLI/Launcher，因此此项仍是生命周期依赖。视觉子项已补齐：当前全 75 Case 各有一张 DeepSeek 原生读图记录，75/75 像素 hash 与 PNG/sidecar 一致，详见 [`visual_case_corpus_deepseek_read.md`](../../reports/acceptance/stage3/visual_case_corpus_deepseek_read.md)。
- [x] 记录当前离线 replay 不需要优化证据的原因：该任务只验证工具执行/身份/资源，不修改 Candidate、不提出性能假设；当前版本单 scope Agent evidence-use 已由 uptake Session 单独记录。见 [`evidence_use_status.md`](../../reports/acceptance/stage3/evidence_use_status.md)。
- [x] 不要求工具给 root-cause conclusion，也不将 timeline gap 当成原因。

## Phase 4 — 离线泛化与后续 Agent 评估

- [x] **Task 9 — Formal 60 / Held-out 15 离线回放**：最新 renderer CSV 整数解析 digest `c2a6256ae7c65e365862d6521561f3717b6435661eff467d797a01cf7fe6ce31` 完成 202/203 Formal、24/24 Held-out 成功 query/render/identity match，execution errors 0、hardware actions 0；完整结果见 [`current_digest_full_replay.json`](../../reports/acceptance/stage3/current_digest_full_replay.json)。此前 Catalog 分页 digest `cb819ccb1b171d6dd2b7179cd272be22c4a9e56b774df132cd511918868a2a99` 的 SQL response bytes 和 wall-time 仍见 `offline_replay_summary.md`。200 ms RSS 采样属于前一 digest `ef91d6c9…`，见 `corpus_resource_replay.json`，不代表本次 renderer parser 修复。
- [x] 当前版本多 scope uptake：Held-out Session `20261125T020626Z_ea60830b469a` 明确发现并分别使用四个 scope；四 scope query/render Profile、Candidate、scope、Trace hash 一致，四个 PNG hash 与 sidecar 回执相符。Agent 将 SQL observation 写入 Candidate note、形成假设和单次 Evaluate。该较早 Session 的四次 Pi native `read` 均因 inline-image size limit 没有交付像素；后续 DeepSeek rerun 已在同一 Agent Session 成功交付 4/4 PNG，结果见 [`multiscope_uptake_deepseek_20261125T064521Z.md`](../../reports/acceptance/stage3/multiscope_uptake_deepseek_20261125T064521Z.md)。
- [x] **Task 10 — Uptake/证据使用/效果分层验证**：当前 DeepSeek 单 scope、Held-out 四 scope 和 Formal 八 scope uptake 均有 live 记录，SQL observation→hypothesis→Evaluate 证据链已在四 scope Session 验证；8-scope read smoke 完成 1 Profile、8/8 scope query/render/read identity 与像素 hash 匹配，但不改 Candidate、不 Evaluate，Finish 因无 Snapshot 记录 `no_valid_snapshot`。75 Case 图像已全覆盖原生 read；read-only Finish smoke `20261125T105116Z_bc6ded5062f9` 再次验证单 scope DeepSeek 像素交付与未修改 Candidate correctness baseline（Evaluate 1222.219 us，Finish 1220.5495 us）。Task 10 分层验收已完成：uptake 和 evidence-use 有成功记录；匹配 Basic/Perfetto 尝试因 Basic arm 两次 Evaluate correctness fail 而未产生有效配对结果，因此性能效果保持未建立、没有性能归因。硬件额度耗尽后的同 Session 续行是独立的 Stage 3 生命周期门，仍在 Checkpoint C 标记开放。只有要分别归因 SQL 或 renderer 时才需 SQL-only/render-only ablation。失败账本见 [`deepseek_matched_pair_20261125T100022Z.md`](../../reports/acceptance/stage3/deepseek_matched_pair_20261125T100022Z.md)。证据见 [`multiscope_uptake_deepseek_20261125T064521Z.md`](../../reports/acceptance/stage3/multiscope_uptake_deepseek_20261125T064521Z.md)、[`image_read_finish_uptake_deepseek_20261125T054326Z.md`](../../reports/acceptance/stage3/image_read_finish_uptake_deepseek_20261125T054326Z.md)、[`deepseek_eight_scope_read_20261125T090826Z.md`](../../reports/acceptance/stage3/deepseek_eight_scope_read_20261125T090826Z.md)、[`deepseek_readonly_finish_20261125T105116Z.md`](../../reports/acceptance/stage3/deepseek_readonly_finish_20261125T105116Z.md) 和 [`visual_case_corpus_deepseek_read.md`](../../reports/acceptance/stage3/visual_case_corpus_deepseek_read.md)。
- [x] 新增 DeepSeek Held-out 四 scope live rerun：同一 Session 原生读取四张图像并获得实际像素；模型记录分 scope Runtime/PMU/source observation→hypothesis→Candidate edit→Evaluate，Evaluate 与独立 Finish 均通过。结果证明本次 visual evidence delivery/use，不证明 Perfetto 的性能收益。机器记录见 [`multiscope_uptake_deepseek_20261125T064521Z.json`](../../reports/acceptance/stage3/multiscope_uptake_deepseek_20261125T064521Z.json)。
- [x] Task 10 历史与当前证据审计：旧 Stage 2 uptake 的冻结 Mode 与当前实现有 7/15 文件不同；Held-out 中三条已完成 Session 的成功调用各涉及四个 Profile event 和四个 scope ID；另有 42/69/11 次调用全部失败的多 scope Session（其中 41/64/10 次为 scope-selection 错误）。这些 Session 的冻结 Mode 与当前实现有 10/15 文件不同，四个 GPT queue 尝试则因 `no_valid_snapshot` 未调用工具。当前版本 SQL evidence-use 和 DeepSeek 原生 PNG 像素交付均有证据，但新读图 Session 未修改 Candidate，不能证明视觉证据改变了优化决策。版本与结果分层见 [`historical_heldout_session_audit.md`](../../reports/acceptance/stage3/historical_heldout_session_audit.md)、[`evidence_use_status.md`](../../reports/acceptance/stage3/evidence_use_status.md) 和 [`agent_uptake_readiness.md`](../../reports/acceptance/stage3/agent_uptake_readiness.md)。
- [x] 前一轮后续硬件实验按 proposal 完成单 scope image-read smoke 的 Profile/query/render/read 部分（1 Profile、0 Evaluate）；原生 PNG read 未交付像素，且独立 Finish 因无合法 Snapshot 未能启动，记录见 [`image_read_uptake_session.md`](../../reports/acceptance/stage3/image_read_uptake_session.md)。
- [x] 新一轮 DeepSeek finish smoke 完成 1 Profile、1 unchanged-Candidate Evaluate、1 独立 Finish；Evaluate 发布 `snapshot_000002`，Finish 通过且 Candidate/tuning hash 在各工作副本保持不变。原生 PNG read 成功交付真实像素，记录见 [`image_read_finish_uptake_deepseek_20261125T054326Z.md`](../../reports/acceptance/stage3/image_read_finish_uptake_deepseek_20261125T054326Z.md)。性能对照或工具消融不在本次授权内。
- [x] 新增 Formal 八 scope live DeepSeek smoke：8-device/8-trace Case 用 1 combined Profile 获得 8 条独立 Catalog scope；每条 scope query/render/read 成功，8/8 Trace identity 和 PNG/sidecar/native pixel hash 匹配；候选未变、未 Evaluate。因无 Snapshot，Finish 记录 `no_valid_snapshot`；不属于性能对照。详见 [`deepseek_eight_scope_read_20261125T090826Z.md`](../../reports/acceptance/stage3/deepseek_eight_scope_read_20261125T090826Z.md)。

### Completion

- [ ] 两个 Tool 覆盖真实单、多卡，多 dispatch，稀疏/密集、长 trace、缺失和异常输入。
- [ ] Query/render 可用一份 Trace Catalog 协同，提供身份、范围、证据来源和限制。
- [ ] Mode 能按问题调用工具、理解结果并合理降级，硬件预算不会意外阻断只读分析。
- [ ] 原始 combined Profile 永远保持完整可读；SQL 只代表 converted Runtime trace。
- [ ] 工具成功、Agent uptake、证据使用、候选正确性、clean latency 和硬件动作分别报告。
- [ ] 全部实现范围、回放盲区和未验证结论清楚记录在 Stage 3 report。
