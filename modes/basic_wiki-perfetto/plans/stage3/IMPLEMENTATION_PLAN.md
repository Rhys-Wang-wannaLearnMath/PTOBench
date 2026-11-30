# Stage 3 实施计划：升级 Perfetto SQL、泳道图与 Mode 工作流

状态：Formal 60 / Held-out 15 离线回放和 Task 6 overview/focus 代表性验收已完成；75 个 Case 各一张 overview 均完成 DeepSeek 原生像素读取并匹配 PNG/renderer/sidecar hash。67/75 overview 的精确事件标签仍难读，但不属于 overview-layout 验收失败；事件身份和时间以 SQL、focus 图核对。单 scope、Held-out 四 scope、Formal 八 scope 有当前版本 uptake/read 记录。新增 Session `20261125T105116Z_bc6ded5062f9` 使用 Mode-local `.env` 的 DeepSeek，完成 1 Profile、4 次成功 query/render、原生 PNG read、未修改 Candidate 的 Evaluate（1222.219 us）和独立 Finish（1220.5495 us）。预算耗尽后的同一 Agent 只读续行仍受公共 Launcher 生命周期限制；matched Basic/Perfetto 对照未得到有效性能数据，不报告性能收益。本计划以 [`INVESTIGATION.md`](INVESTIGATION.md) 的代码与实验记录为依据，任务完成标准见 [`TASK_CHECKLIST.md`](TASK_CHECKLIST.md)，输入覆盖见 [`TEST_MATRIX.md`](TEST_MATRIX.md)。

本轮证据：`reports/acceptance/stage3/trace_catalog_audit.json`、`profile_coverage.md`、`representative_offline_replay.json`、`formal_60_offline_replay.json`、`heldout_15_offline_replay.json`、`corpus_resource_replay.json`、视觉对比报告和 `offline_replay_summary.md`；逐项范围和未验收门见 `reports/acceptance/stage3/implementation_audit.md`。最新完整 Mode-local suite 为 `138 passed`。当前 renderer CSV 整数解析 digest `c2a6256ae7c65e365862d6521561f3717b6435661eff467d797a01cf7fe6ce31` 全量回放完成：202/203 Formal 与 24/24 Held-out scopes 成功 query/render/identity match，execution errors 0、hardware actions 0，详细结果见 `reports/acceptance/stage3/current_digest_full_replay.json`。此前 Catalog 分页 digest `cb819ccb1b171d6dd2b7179cd272be22c4a9e56b774df132cd511918868a2a99` 的资源和视觉回放记录仍保留。renderer 回执和 sidecar 新增 overview/focus 类型与默认尺寸 focus 可读性提示；当前全量回放覆盖 226 张成功 overview。200 ms RSS 复采峰值 2,974,212,096 / 2,082,455,552 bytes 来自前一资源采样 digest `ef91d6c9…`，不作为本次 renderer parser 修复的资源结果。对不可能满足的极小自定义结果上限有明确验证错误和回归测试；默认 32 KiB 限额下两个 replay 的响应都小于限额。1,273 个原始 artifact、1,517,978,165 bytes 已再次 hash 核验，0 mismatch，结果见 `raw_artifact_integrity.json`。已对 5 个代表 Profile 执行 18 条 cookbook 查询；SQL track ID→visible UI track 映射已覆盖六个独立 scope、五个 Profile，见 `track_mapping_samples.md`。此前 15 张、10 个 Case 的图像和六张映射 PNG 已通过 Pi native `read` 检查。最新 DeepSeek Held-out four-scope uptake 将 live session 内原生像素读取扩展至 4/4 图像，query/render identity 4/4 匹配；overview 布局验收已通过，但 67/75 overview 标签难以精确识别事件；该可读性限制不构成 Task 6 失败。详见 `multiscope_uptake_deepseek_20261125T064521Z.md` 与 machine-readable JSON。

本轮新增的 image-read fallback 规则已由 Mode-local 回归覆盖：inline-image size-limit 直接标记 visual unavailable 且不重渲染同一视图；其它瞬时读错最多重试同一路径一次，随后只使用 SQL/sidecar，不声称收到像素。另有 8 张既有 PNG 完成本地原尺寸检查（其中 7 张未被之前的 Pi native-read 记录覆盖），身份及 sidecar hash 匹配，观察见 `reports/acceptance/stage3/visual_local_readback.md`。本地检查不等同 Pi native `read`。此后 DeepSeek 对 75 个 Case 各完成一次 native read；这是广覆盖的像素投递检查，不代表每张 overview 的事件文字都可读，也不代表所有 scope/focus 均验收。

2026-11-25T064521Z DeepSeek Held-out multiscope uptake rerun completed under the Mode-local `.env`: all four explicit scopes had successful query/render identity matches, and all four PNGs arrived as native `image/png` blocks with matching pixel/file/renderer/sidecar hashes. The Agent linked Runtime, PMU and source evidence to a hypothesis and Evaluate; correctness passed, but this is not a matched performance result. Overview event-label readability and same-Session post-budget continuation remain open after the 75-Case native image-delivery check. See `reports/acceptance/stage3/multiscope_uptake_deepseek_20261125T064521Z.md` and `.json`.

## 目标与边界

全面改善 `perfetto_query`、`render_swimlane` 和 `basic_wiki-perfetto` 的配合，使 Agent 能在单 trace、多卡、多 dispatch、事件密集和部分数据缺失等场景下，较少猜测地选择证据、得到有范围和身份说明的结果，并把结果用于一个可验证的优化假设。

Stage 3 使用已经存在的 Formal 60 combined Profile 作为主要离线输入。先做盘点和代表样本回放，再扩到其余 Formal Profile；Held-out 作为实现冻结后的独立回放集。现有数据不要求 60 个 Case 重采 Profile。只有当输入盘点证明某类关键格式/采集状态缺失时，才提出最小补充采样计划。

本计划本身不授权或启动 NPU/Agent 实验。Stage 3 第一阶段只改 `modes/basic_wiki-perfetto/`。不改 PTOBench 公共 CLI、设备锁和硬件计数、不改 PTOAnalyzer 或其它 Mode。两个 Tool 继续只读；`ptobench evaluate` 仍是正确性与 Clean Latency 的权威来源。

## 现状带来的直接改进要求

1. **多 trace 选择必须从猜 ID 变成可发现。** 203 份 Formal 泳道记录分布在单 trace、双 trace、四 trace、八 trace Case 中；还有 2 卡对应 4 份记录的多 dispatch Case。trace 数不能直接代替卡数或 rank 数。两个 Tool 必须共享清楚的 scope 清单，并在 metadata 不足时如实标记未知。
2. **SQL 要有更完整的 PyPTO 查询路径。** Agent 应能先发现真实表/列/事件，再做总览、按轨道/事件分组、时间窗和事件明细查询；大结果、无结果、schema 不匹配、超时都需有清楚的状态与下一步。输出行数上限不能误导成处理工作量上限。
3. **泳道图要适配密集、多层、多轨道和多 trace 输入。** 完整 overview 用于看布局，focus 图用于看局部事件。名称重叠/缺失、轨道过多和缩放后文字不可读应有明确处理。多 trace 默认分别展示，未经验证不得拼接或叠加时间线。
4. **两工具要组成可核对的证据闭环。** Query 与 image 至少绑定同一 Profile event、Candidate digest、scope、Trace hash 和绝对时间窗；query 选出的事件应能定位到 renderer 的轨道/高亮，失败或截断要显式反馈。
5. **Agent 需要学会选择何时用哪类证据。** Stage 2 证明了 4 次 SQL、1 次 renderer 成功及首次编辑前读图；之后 transcript 大量使用 Bash 搜索编译材料。现有记录没有证明工具调用改变了优化决策或减少无效试验。因此 Mode 要区分 Runtime 时间线、编译器、PMU、源码等问题，减少重复倾倒数据，并记录观察、假设和验证之间的关系。
6. **硬件预算耗尽不能掐断只读分析。** Stage 2 的一次 Profile-only smoke 发现预算用完后 Launcher 在 SQL/render/read 前关闭 Agent。必须明确配置或生命周期验收：Profile/Evaluate 受硬件预算约束，SQL、转换、渲染和读图是只读工作流，但 Agent 在预算耗尽时仍需能完成已启动的分析与收尾。

## 目标架构与结果契约

继续使用现有两个 Tool，不先增加独立的 scope-list Tool。先验证用共享 Trace Catalog、可恢复错误和受限批量接口能否完成目标；只有两个接口无法承载时才提出增加 Tool 的设计变更。

### 共享 Trace Catalog

每个可查询/渲染 Profile 提供一份一致的 Trace Catalog。每个 scope 条目应尽可能包括：`scope_id`、Profile event、Case、完整 Candidate SHA-256、原始输入相对路径与输入 hash、converted Trace SHA-256、设备/rank/dispatch/capture 标签及标签来源、trace 时间范围、转换状态和缺失字段。标签只能来自真实 Profile 元数据或可追溯来源；文件次序、scope hash 本身和工具推测不能被当作设备身份。

多 trace Profile 初次使用时要有可发现路径：可以由 `perfetto_query` 的 inventory 操作返回，也可以由 scope 缺失错误同时返回分页 Catalog。Task 2 要用 Pi 调用可用性、schema 清晰度和调用步骤数选择简单方案。`render_swimlane` 应接受同一 `scope_id`，并在结果中回显相同 Catalog 身份。

### Query 结果契约

保留 bounded read-only PerfettoSQL。成功结果至少标记：Profile/Candidate/scope/trace 身份、query SHA-256、列和单位、返回行数、截断状态与原因、查询耗时、选择时间窗（可直接传入或能从 query 复算）。若支持分页，应只给具有稳定排序语义的查询签发续页游标；任意 SQL 没有稳定顺序时，不生成会跳行/重复行的伪游标。

Tool 给的是证据摘录和继续分析所需信息，不是根因分类器。空结果和数据缺失要分开；错误说明下一步可做什么（例如列出 scope、发现列、缩小时间窗、先聚合）。若执行过程或结果超过资源界限，明确说明超限阶段和已返回部分，不静默截断。

### Render 结果契约

结果至少标记：Profile/Candidate/scope/trace 身份，`view_kind` overview/focus、requested/actual displayed window、默认尺寸 focus 的按需放大提示、选择轨道与已解析/未匹配/歧义轨道、SQL 高亮 query hash 与事件数/截断、截图尺寸和 SHA-256、UI 构建版本及错误/降级状态。视觉图像是 SQL/Runtime trace 的辅助视图；精确计数、延时和身份以可复算查询及 Profile 来源为准。

### 不同层次证据

- PerfettoSQL 查询当前 converter 生成的 Runtime Trace；不能代表所有 PTOBench combined 输出。
- Compiler hint/IR、PMU CSV、原始 `deps.json`、Scope 与其它 artifacts 仍由原文件读取。
- 一个 combined Profile 共享 PTOBench Profile/Candidate 身份，但不同采集内容不一定具有相同采样窗或语义。
- 同步未被源数据证明时，按 scope 单独计算/渲染；禁止跨 rank 算 overlap、因果先后或总体利用率。

## 分阶段实施任务

### Phase 0 — 锁定基线与样本

#### Task 1：审计现有 75 份 canonical Profile 和 Stage 2 行为

审计 Formal 60、Held-out 15 的 Profile 身份、Candidate hash、硬件/版本、泳道输入数、scope 相关元数据、缺失文件、输入大小和原始 artifact hash。将最早的 single-scope pilot、成功单卡 uptake、已有多 scope 失败日志、Stage2 离线验收逐项分类；失败日志尚未纳入仓库时，注明路径、来源和不可复核范围。区分“索引存在”“已转换”“SQL 成功”“render 成功”。

**交付：** 机器可读 `trace_catalog_audit.json` 和简洁 `profile_coverage.md`。

**验收：** 60 Formal、15 Held-out 的覆盖计数与现有 coverage audit 对得上；203 Formal/24 Held-out swimlane 文件计数可重算；代表样本身份、设备数和 scope/dispatch 关系有来源；没有重跑硬件。

**依赖：** 无。**预计改动：** 仅 Mode-local planning/reports/tests。**规模：** 中。

### Phase 1 — 先做代表样本纵向闭环

#### Task 2：设计并实现共享 Trace Catalog 与多 scope 选择

对代表的单卡、2 卡、8 卡及“2 卡/4 trace”Profile 建立统一 scope 清单。评估两种最小调用方式：查询 Tool 的 `inventory` 操作，或在未给 scope 时返回可翻页 Catalog 的可恢复响应。为 Catalog 定义身份、标签来源、unknown/unsupported、单个 scope 转换失败和 partial Profile 的表达；明确跨调用的 Profile/Candidate 绑定及转换状态缓存身份。

**交付：** Catalog JSON shape、接口/调用序列说明、单元与 Pi bridge 测试。

**验收：** Agent 能用一次发现流程分辨 rank/device 与 dispatch scope；标签未知时明确显示 unknown；无 scope 的多 trace 请求不执行任意默认 trace、不要求手工猜 ID；错误能在下一次调用中恢复；query/render 对同一输入返回完全一致的 Catalog 条目。

**依赖：** Task 1。**规模：** 中。

#### Task 3：升级 SQL 的 PyPTO Schema 适配和证据查询能力

从真实 converted trace 形成兼容矩阵和查询 cookbook。至少覆盖表/列/track/schema 发现，事件名与轨道清单，按事件/轨道聚合，duration 分布和极值，绝对 ns 时间窗，切片明细，层级/flow 查询（仅当 trace 真有对应关系），以及分 scope 独立摘要。明确 `ts`、`dur`、空/未结束记录、零持续事件、轨道 null 名称、重叠任务和“duration 求和不等于 wall time”的语义。检查 PerfettoSQL CTE/module/analysis-table 等实际常用表达式是否被 validator 接受并在 pinned Trace Processor 工作。

**交付：** schema/field map、PyPTO SQL cookbook、可回放查询夹具。

**验收：** 每个 cookbook 查询在固定 Perfetto 版本下通过至少一个真实 Profile 和一个边界夹具；缺字段不会被当零或通用表假设；unsupported 关系明确回到原始 `deps.json` 等来源；不输出推断根因。

**依赖：** Task 2。**规模：** 中。

#### Task 4：升级 SQL 的结果规模、恢复性和多 scope 执行

在现有 1000 行/32 KiB 返回和 100,000 行 session analysis table 边界上，区分返回行限制、Trace Processor transport 截断、analysis-table 输入截断、结果字节截断、执行超时。测量排序/聚合/多 scope 重复执行成本；定义用户可理解的分页或“先聚合再取样”策略。若目标相同的 SELECT 需要作用于一组 scope，评估上限明确、每 scope 单独返回的 batch query；不得用跨 scope SQL join 混合未同步的数据。

同时审查 SQL 检查器与 Perfetto v59.1 的实际语法交集：保留只读、单语句、沙箱、查询超时和内存上限；不开放任意文件、网络、数据库写入、加载扩展。测量 query wall time/rows/bytes。对坏 SQL、未知表列、错 scope、超时和相同失败重复调用提供有用反馈，并避免 Agent 反复发同一失败请求。

**交付：** 有界结果/分页协议决策、错误对照表、性能基线。

**验收：** 大结果能明确续查或缩小；任意排序不稳定查询不会给错误 cursor；同 SQL 多 scope 结果逐条保留 scope 身份；重放历史 scope 错误可在错误/第一次重试处恢复，不出现重复几十次的同错请求；资源边界与禁止语句测试通过。

**依赖：** Task 3。**规模：** 中到大；若涉及不同模块可拆 SQL 语义与跨 scope 批处理两个 PR/子阶段。

#### Task 5：升级泳道图的轨道发现、选择与多 scope 回执

建立每个 converted trace 的 track inventory，包含可得的 track id、名称、父子层级、类型、所在 process/thread、对应 scope，以及字段来源。审计当前 substring/regex 轨道选择在重复名称、相似名称、长名、正则字符、缺名情况下的实际行为。优先按稳定 track identity 选择；如果官方 UI 当前接口只能按名称搜索，则使用唯一限定名并将歧义反馈给 Agent。支持一个 scope 的正常 render，另评估对一个受限 scope 列表连续生成独立图片的必要性。

**交付：** track selector 行为规范、轨道清单示例、歧义与缺失 fixture。

**验收：** 请求轨道逐项返回 resolved/missing/ambiguous；不能把 substring 命中宣称为精确选择；双卡相同名称轨道可被区分或清楚地标记无法区分；不同 scope 仍各自独立。

**依赖：** Task 2。**规模：** 中。

#### Task 6：升级泳道图的可读性、窗口与输出资源管理

用 Stage2 1280×720 real screenshot、dense/multi-track Profile 评估 overview 与 focus 的阅读任务。测试轨道密度、event 密度、长 trace、时间窗口边界、短事件、SQL Debug Slice Track、viewport 尺寸与读图可行性。确定何时分组/折叠轨道、分范围 render、提供可选较大 viewport、或对选中轨道/事件单独出图；仅保留能提高 Agent 读图而不大幅增加输出的机制。为 Agent 反复 render 设置图片产物容量/数量与明确清理策略；清理范围只限 Mode 生成的 PNG/sidecar，不触碰原始 Profile。

**交付：** renderer 场景规范、图像可读性 rubric、性能/产物保留决策。

**验收：** overview 可读整体时间布局；focus 可读事件名并能与 SQL 核对；图像不是只靠 path/sidecar 视为已读；UI 降级/显示窗不可读/截图失败显式返回；生成文件有界且正在引用的文件不会被提前删除。

**依赖：** Task 5。**规模：** 中。

### Phase 2 — 连接工具与修缮 Mode

#### Task 7：统一 SQL→泳道图→SQL Evidence Contract

为 SQL 与 render 回执建立相同身份字段，并给 Agent 一个短小可执行的接力协议：选 scope → 运行小型 summary query → 按问题决定 overview 或 focus → 使用 Pi 原生 `read` → 对视觉观察做 SQL/原始源回查。高亮 SQL 必须能和上一步的 query digest/目标事件集合核对；窗口以 absolute ns 表达，并同时保存 UI 实际显示窗口。render 多 scope 批量时每张图分别关联 scope、窗口与 hash。

**交付：** 双工具公共 metadata 契约、Pi end-to-end fixture、Mode-facing evidence table。

**验收：** Profile event/Candidate hash/scope/Trace SHA-256 全部一致；query 时间范围、返回/截断数量、高亮查询摘要和图像实际显示范围一致或明确解释差异；图像中的精确数值能回到 SQL；改 Candidate/切 Profile 后旧结果不能静默重用。

**依赖：** Tasks 3–6。**规模：** 中。

#### Task 8：改进 basic_wiki-perfetto 的分析和迭代工作流

修订 `prompt.py`、`instructions.md`、Perfetto Skill/cookbook 和 acceptance rules，让 Agent：

1. 先判断当前任务的问题是否能由 Runtime trace 回答，遵循单次简短首轮检查；有多个 scope 时先发现后选择，不重复查询全量明细。
2. 依证据类型路由：Runtime 区间/轨道并行问题用 SQL/泳道图；Compiler hint/IR 用原始编译材料；硬件计数用 PMU；源码结构用代码。原始 combined Profile 永远保持可读。
3. 将观察写成精简的“观测事实—待验证假设—下一项实验/验证—结果”记录。无关或不足以区分假设时直接说明，不要求工具给根因结论。
4. 以 Overview 与 focus 按需使用图片；首轮检查后不机械重复 overview。对同一错误/同一无变化 query 不无限重试；有具体失败原因时降级到其它原始证据。
5. 区分 baseline Profile 与修改后 Candidate。若需要观察优化后的 trace，先评估预算和问题价值，再执行一次 combined Profile；否则用 `evaluate` 结果验证 clean latency，不把 baseline trace 说成改后行为。
6. 将 Perfetto 工具调用计数和 PTOBench hardware-action 计数分开；让所有只读分析在 hardware-action budget 耗尽后仍能完成。评估预算规则、实验 YAML/Runner 生命周期是否需要只在 Mode 内调整；若公共 Launcher 本身不允许，则说明必要的公共依赖，不私自改 PTOBench。

**交付：** concise Mode analysis protocol、evidence-use acceptance report、budget-lifecycle test。

**验收：** Prompt/Mode tests 覆盖单/多 scope、缺 trace、Profiler 不可用、budget=0、profile consumes last slot、Candidate/profile 不匹配、raw compiler/PMU path；真实或受控 transcript 证明 Agent 将某条证据联系到假设/验证或有理有据跳过；direct raw file access 未被屏蔽。

**依赖：** Task 7。**规模：** 中到大；prompt、Runner/lifecycle 和验收器如各自超过 5 个文件，应拆分。

### Checkpoint A — 代表样本纵向验收

- [ ] Task 1–8 的目标实现均只在 `modes/basic_wiki-perfetto/`。
- [ ] 单卡、多卡、8 卡和同 rank 多 dispatch 都能通过 Catalog 得到正确 scope。
- [ ] SQL 摘要、renderer 图片和后续 query 使用相同、完整身份与对应的绝对时间区间。
- [ ] PMU、Compiler、IR、依赖等原始 combined Profile artifact 仍可读且哈希未改变。
- [ ] hardware-action budget 为 0 或刚耗尽时仍能完成已经开始的只读 query/render/read/finish。
- [ ] 有性能/内存/截图数据，以及 Agent 使用证据；没有未经证明的根因或性能因果 claim。

### Phase 3 — 泛化验收与必要的 Agent 实验

#### Task 9：Formal 60 全量离线回放与 Held-out 15 冻结回放

代表样本通过后，对 Formal 60 全部可用 Profile 运行 Converter/Trace Processor 兼容回放，记录每份 Profile 的 conversion、query、render coverage 与成本。锁定实现后，在 Held-out 15 回放；优先检查此前多 scope 错误 case 和多卡成功 case。Held-out 回放用于评估泛化，不对每个 Held-out Case 单独修改规则。

**交付：** `offline_replay_formal60.json`、`offline_replay_heldout15.json`、缺失/不支持类别报告。

**验收：** 覆盖比例以真实成功回放计算；失败类别和原始 Artifact 身份可定位；多 scope 没有身份误配；性能数值复跑稳定；Held-out 不参与开发迭代。

**依赖：** Checkpoint A。**规模：** 中到大，纯离线，不计硬件交互。

#### Task 10：Agent uptake、证据使用与优化效果的分层验证

先审计已有 held-out Basic/Perfetto 结果能否用于 Stage3 对照：模型、初始 Candidate、硬件环境、tool/schema 版本、budget、Profile 身份、工具记录是否匹配。旧版本运行可作为诊断先验，不能当升级后的成功证据。按必要性逐层进行：

- **Uptake 小试：** 选择单 scope 和多 scope 代表 Case，证明模型能发现 scope、成功 query/render/read，并在有限调用内完成；记录失败和重复率。
- **证据使用：** 检查 observation→hypothesis→experiment 链，不能以 tool invocation 代替 evidence use。
- **性能收益：** 只有要声称改进时才做成对 Basic vs Perfetto 的控制实验；匹配 Case、模型、初始 Candidate、设备/软件、预算和随机性。硬件动作中 Profile 与 Evaluate 分项记录。
- **工具作用归属：** 两 Tool 一起比较只能支持 Mode 整体的结果。若论文/报告要分别声称 SQL 或泳道图贡献，另做小规模 SQL-only、render-only、both 机制对照；在没有这种对照时不拆分归因。

可优先复用已有 12 个 Held-out paired case 的素材作样本选择，但升级后的 Agent 使用/收益必须有新的对照证据或清晰承认版本不匹配。本计划不授权启动这些运行。

**交付：** Stage3 Agent-use/paired-result report，报告模型/tool version、Profile 与 Candidate identity、工具和硬件次数、token、wall-clock、正确性与 clean latency。

**验收：** 结论分别写明工具可用性、调用 uptake、证据使用和性能效果；未完成控制对照时不归因性能变化给某个 Tool；实验前后硬件交互记账清楚。

**依赖：** Task 9；新 Agent/真机试验需在离线验收后单独获得明确执行安排。**规模：** 中到大。

## 风险与决策门

| 风险/未知 | 决策方法 |
|---|---|
| audit 中有记录但 Profile 归档在外部路径或权限不可读 | Task 1 把“索引覆盖”和“当前可读/可回放”分开。先用可读 corpus 开发；缺失项列为补采决策，不声称全量已验证。 |
| rank/dispatch 标签无法从原始输入确定 | 返回 source path、scope ID 与 `unknown`; 可依据芯片时间线独立分析，但不能给假身份。 |
| 分 scope 逐次 converter/query 会重复耗时 | Task 4 测 cache/switch cost，再比较 bounded cache、按 Profile 预转换、scope batch 三种方案的真实内存/耗时；不预先引入全局长驻进程。 |
| Perfetto UI 按名称选择轨道且名称重复 | 名称选择对重复项报告歧义；精确 SQL `track_id` 通过 bridge 映射到 UI track ID/URI/path/visibility。六个真实 scope、五个 Profile 已核验映射；仍需更广语料覆盖。 |
| Output限制无法支持任意 SQL 的可靠翻页 | 仅对稳定 ORDER BY 定义游标；其他查询提示聚合/收窄。结果上限不是扫描成本上限，持续保留超时和内存隔离。 |
| Mode budget 由公共 Launcher 强制终止 | 先用已有 session lifecycle 验收；只调 Mode 的预算配置若可解决。需要修改公共 Launcher 时停止并另建决策，不在 Stage3 私自越界。 |
| 视觉上发现空隙但缺少因果事件 | 作为观察记录，按需核对 dependency/compiler/PMU 源；不得自动生成“瓶颈”结论。 |
| 升级前后 Agent 条件不匹配 | 旧数据仅做探索；新效果 claim 需要匹配条件。SQL/render 单独贡献需要消融。 |

## Stage 3 Definition of Done

- 两个 Tool 在实际 Formal/heldout trace 场景下覆盖 scope 发现、PyPTO SQL、结果限制、轨道选择、overview/focus、SQL 高亮、异常恢复和资源控制。
- 多 trace 可被识别且逐 scope 分析；任何比较都显式保留身份和时钟边界。
- SQL 与图像形成同一数据身份的闭环，并带清晰范围、截断、轨道匹配和读图状态。
- Mode 指导 Agent 根据问题选工具和原始文件；一轮调用后能形成可验证的候选思路或有理由地不用某种证据。
- 原始 combined Profile 所有内容仍可读；工具和图像不改变 Profile artifact。
- tool call、Profile/Evaluate action、正确性、性能、证据使用分别统计。
- Formal 与 Held-out 离线回放、Mode 生命周期、Pi native image read、性能/内存资源测试通过；所有适用性和无法验证项被清楚列出。
- 不对工具的根因判断或独立性能贡献作超出证据范围的结论。
