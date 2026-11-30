# Stage 3 验收与覆盖矩阵

此矩阵用于实现后的 offline、Mode integration、held-out replay 和 Agent uptake 验收。Formal 60 combined Profile 是主要开发数据；Held-out Profile 在设计冻结后用于独立回放。Coverage audit 的 record 数是输入证据，不代表当前 Perfetto converter/Tool 已成功处理这些记录。

## A. Profile 与真实 Case 覆盖

| Profile/Case 类型 | 代表样本 | 验证重点 |
|---|---|---|
| 单卡、1 trace | `deepseek_v4.sparse_attn_flash` | 默认单 scope、表/列/track 发现、可能缺少 `name_map` 的名称回退、完整 SQL→overview→focus 闭环。 |
| 双卡、2 trace | `deepseek_v4.lm_head_tp2_flash` | Scope Catalog、设备标签来源、逐 trace query/render、一致身份回显。 |
| 8 卡、8 trace | `deepseek_v4.prefill_moe_ep8_demo` | 长 Catalog、多个 scope 的顺序/批处理成本、高基数事件、逐 scope 输出不混淆。 |
| 2 卡、4 trace | `deepseek_v4_flash_dspark.prefill_layer_hca_flash` | 同卡多个 dispatch/capture 可能性；scope 个数不等于 device/rank 个数；标签需来自输入元数据。 |
| Held-out 多卡、历史工具调用失败 | `deepseek_v4.moe_ep_ep4_flash` | 冻结后的 scope 错误恢复；Catalog 可发现；Trace identity 和 render/query 一致。 |
| Held-out 多卡成功对照 | 从 Stage 2/heldout logs 选择已确认 SQL、render 成功的 Profile | 确认新返回字段和 Catalog 不破坏旧式成功流程。 |
| 大事件数、长轨道名、轨道名重复 | 从 60/15 scope 审计实际选 | Schema、排序、输出大小、选轨歧义、UI可读性与耗时。 |
| 缺失、空文件、损坏输入、未知转换版本 | 安全合成夹具或现存失败归档 | `missing`、`empty`、`invalid`、`unsupported`、converter failure 的边界和恢复路径。 |

优先对 Formal 60 做 lightweight audit，再从各结构分层选择约 8–12 个完整 real replay。若 CPU 与资源可承受，再做 Formal 60 全量重放。原始输入路径/hash、Trace Processor 版本、converter 版本和 Replay 结果必须分开记录。

## B. Trace Catalog 与多 scope 身份

| 场景 | 通过条件 |
|---|---|
| Profile 仅一个有效 scope | 不要求 Agent 猜 ID；回执仍显式返回 scope 和来源。 |
| 多 scope 但调用未指定 scope | 返回有限且可继续的 Catalog 响应；不隐式选择第一条；后续 scope 调用可验证属于同一 Profile/Candidate。 |
| 8+ scopes 或 Catalog 太大 | 清单分页/摘要稳定，游标只续读，不改变 Profile、权限或 scope 选择。 |
| 同设备多 dispatch / rank 元数据缺失 | scope id 与原始路径可靠；device/rank/dispatch 字段显示 unknown/ambiguous，不从文件序号推断。 |
| Scope 转换失败但其它 scope 成功 | 部分成功可被读取；逐条状态清楚；单 scope 失败不伪装为整个 Profile 成功，也不丢失其余 scope。 |
| Profile/Candidate 切换后重放旧 scope | 拒绝或要求重新发现；不允许 stale Catalog、trace hash 或 Candidate digest 静默复用。 |

## C. SQL Tool 场景

| 场景 | 通过条件 |
|---|---|
| 表/列/事件/track discovery | 只报告所选 scope 的实际 Schema；示例经 pinned Trace Processor 运行，不把 `slice`、列或模块假定成所有输入都存在。 |
| 事件/轨道计数、分组、duration 分布 | SQL 结果可被独立复算；duration 求和与 wall-time 区分；输出说明单位及取样/截断。 |
| 时间范围、长短事件、零/空 duration、非整数或超界 ns | 边界用有符号 64 位 ns 精确核对；空值不当零值；浮点、超界值或溢出区间不得静默截断，应计 warning；过滤是否包含 end bound 有一致说明。 |
| track hierarchy/flow/dependency | 只在 trace 实际含有相应表/flow 时查询；外部 `deps.json` 不会凭空出现在 Trace Processor 中。 |
| 多 trace 同类查询 | 每条结果包含scope身份；若提供 bounded batch，结果逐scope分组，绝不跨未验证 clock 做 join/overlap。 |
| 行限制、字节限制、Trace Processor transport 截断、analysis table 行上限 | 状态区分“返回被截断”和“分析输入本身被截断”；有返回数/上限/后续建议。 |
| 分页/续查 | 仅对稳定排序设计有界续读；同页无漏项/重复；Profile、Candidate、scope、query digest 变化时游标失效。 |
| CTE/module/session-local table | 当前 validator 通过并在版本锁定的 binary 上执行；写操作/多语句/外部文件/网络不可用；重复创建临时表结果可预期。 |
| SQL 语法错/表列不存在/timeout/unsupported/missing data | 错误分别可识别且建议下一步；Agent 能从错 scope 恢复；不会把执行错误表示为空 rows。 |
| 重复失败 query | 不重复发同一错误 SQL 无数次；错误中提供原因类别/已用预算/可以修改什么。 |

### SQL 成本基准

在固定环境报告冷转换、Trace Processor 冷启、热 query、scope 切换、跨 scope 相同 query、聚合与 raw-row query 的 wall time/CPU/峰值 RSS/输出 bytes。测试大 Profile 和有多个 scope 的样本。若加入缓存或 batch，记录缓存键、容量上限、淘汰、安全身份与 before/after 成本；若未测出需要，则保留简单单 session 行为。

## D. 泳道图 Tool 场景

| 场景 | 通过条件 |
|---|---|
| Overview | 能看到 trace 总体活动和主轨道布局；结果可回读实际窗口、Profile/Candidate/scope/trace hash。 |
| SQL-selected focus | SQL 返回的 `ts`/`dur` 与绝对 ns 窗匹配；UI实际显示范围记录；选择事件可以在图中高亮。 |
| SQL highlight 和查询回执 | Query digest 及命中事件数一致；越窗/截断/highlight row 不兼容被说明；超行数时不把部分高亮说成完整。 |
| 轨道名称和选择 | 重名、子串相似、正则字符、长名、空名逐项测试；回执含 resolved/missing/ambiguous；不把 substring 当 exact。 |
| 多/密集轨道 | 展开数量有界；分组、裁剪或拆图保持每张图身份明确；通过人工/模型读图 rubric。 |
| 短事件/高密度/超长时间线与视口 | overview 不冒充细节图；focus 可读事件；1280×720 默认与 1920×1080 focus 选项以同一真实 scope/query 对照；大跨度时间不会把短任务压到不可见。 |
| 多 scopes/multi-card | 每张图有独立 trace origin；不合成同步视图，除非来源与转换器证明时钟可比。 |
| requested range 超界/无 overlap | 明确拒绝/裁剪规则；返回 requested 和实际 displayed 分别值与状态。 |
| 页面异常/clipboard readback 失败/UI工具版本不匹配 | 图片成功但范围无法读取时降级标记；硬失败不报告 render 成功。 |
| PNG 输出重复与存储限制 | 文件大小和遗留图像数可控；清理只作用于 Mode 生成文件；Agent 当前在读图片不被竞态删除。 |
| Pi image ingestion | Pi 原生 `read` 收到真实图像 block；图片 bytes hash 与 sidecar 一致；path 或 metadata 单独不算读图成功。inline-image size-limit 直接标记 visual unavailable 且不重渲染同一视图；其它瞬时读错最多重试同一路径一次后降级到 SQL/sidecar。 |

## E. Query ↔ Render 协同与来源分流

- [x] 同一证据链的 SQL 与 renderer 回执具有相同 `profile_event_id`、完整 `candidate_sha256`、`trace_scope` 和 `trace_sha256`：Formal 60 / Held-out 15 的逐 scope replay 做了身份匹配；visual samples 也逐 scope 保留完整身份。
- [x] Catalog 的 `scope_id`/label/source 在 query 和 render 中一致；不因 scope id 相同而混入另一 Profile：全量回放核对输入 provenance，单 scope / 多 scope 样本仅通过各自 archive 与 scope 明确调用。
- [x] SQL `query_sha256` 与作为高亮输入的 query 摘要相符；时间窗、选中事件数、截断标志和实际 UI 窗之间可互相解释：focus sidecar 记录 query digest、行数、截断状态及 UI 窗口；三个分布边缘样本经重复 SQL 复算，digest 匹配且行数分别为 14、20、20。
- [x] Focus 图的 visible tracks 与 SQL 返回的 `track_id`/track identity 能映射；无法映射时明确标注：六个独立真实 scope（五个 Profile）的实测映射均 resolved、expanded 且 visible，PNG hash 与 sidecar 一致。完整样本表和新四条记录见 [`track_mapping_samples.md`](../../reports/acceptance/stage3/track_mapping_samples.md) 与 [`track_mapping_corpus` JSON 报告](../../reports/acceptance/stage3/track_mapping_corpus/20261124T145511Z_472ce82e/report.json)。六张 mapping PNG 均有一次成功 Pi native `read`，PNG/sidecar hash 一致；逐图观察见 `track_mapping_native_read.json`。这不代表全语料映射覆盖或宽语料可读性。
- [x] Query rows 可以用同一 trace 的第二次 SQL 复算；截图只用于观察结构，不承担精确性能数值：三个 corpus-distribution 样本均在同一 scope 重放 focus query，两次结果行一致，query digest 与 highlight digest 匹配、结果未截断；行数为 14、20、20。完整 hash 见 `visual_distribution_samples.json`。
- [x] 原始 Compiler reports、PMU CSV、Runtime raw swimlane/deps、IR 和其它 Profile 文件在 query/render 前后路径仍可读、hash 未变化：1,273 个记录 artifact 共 1,517,978,165 bytes 重读后 0 size/hash mismatch，见 `offline_replay_summary.md`。
- [x] SQL 返回没有的 compiler/PMU 信息由 raw artifacts 读取；两类来源不会被拼成不存在的单一数据表：Mode 指导和 SQL cookbook 明确区分 converted Runtime trace 与原始 combined Profile；该项为来源路由契约检查，不代表 Agent uptake。

## F. Mode 的分析质量和生命周期

| 用例 | 预期 Agent 行为 |
|---|---|
| 单 scope，任务关心 Runtime timeline | 快速 schema/summary query，按需 overview/focus 和读图；引用具体时间/事件/track后提出待测假设。 |
| 多 scope | 先清单，选择相关 device/dispatch trace；必要时在多 scope 分别做同样 query；不会扫全量每行或合并不同钟。 |
| 任务主要是编译提示/PMU/源码 | 读取对应原始材料；说明 SQL/泳道对当前问题没有判别力，不做形式性 render。 |
| baseline 有 trace、Candidate 已改 | 不把 baseline timeline 当改后证据；需要改后 trace 时明确 Profile action 和预算成本，否则以 `evaluate` latency/correctness 验证。 |
| Runtime trace 缺失/损坏/转换失败 | 记录具体 unavailable path/reason，读取其它原始 Profile，保留优化能力。 |
| Profile 预算不够或 action budget=0 | 不触发硬件动作；已授权 read-only Tool 和普通 raw read 仍可用。 |
| Profile 恰耗尽 hardware action allowance | Mode 工具本身不消费硬件额度；若 Agent 进程仍存活，应能 query/render/read/写结论。公共 Launcher 的额度耗尽关闭边界必须单独实测，不能由 Mode-local 回归推断。 |
| Tool/PNG 读取失败 | 一次有理由的重试后降级；不继续重复同错误，不声称看过 PNG。 |
| Tool evidence 与 edit/evaluate | 记录 observation→hypothesis→edit→evaluate outcome；工具只调用但未进入决策记录不算 evidence use。 |

## G. Agent uptake 与性能评价

Stage 2 archived Session 是历史基线；4 次 SQL、1 次 render 成功且读过 PNG，但该 Session 没有证明视觉查询证据被用于优化方向，也没有 SQL highlight 的 live 使用。升级验收需分别记录：

1. Tool schema 注册和 model-issued Tool calls；
2. Broker 成功/失败/timeout 与是否重复；
3. PNG 是否真实被 Pi `read`；
4. Agent 引用的 evidence 是否可追溯到 query/profile/scope/image；
5. 证据是否连接到假设/实验，而不是泛泛声称“发现瓶颈”；
6. Profile/Evaluate 硬件动作、tools calls、tokens、wall-clock、正确性、clean latency。

对性能作用做结论需要匹配 Basic 与 Perfetto 的 Case、模型、起始 Candidate、设备/软件、预算和随机种子策略。Perfetto Mode 联合表现不等于 SQL 单独效果；Tool attribution 若有需要，要做 SQL-only、renderer-only 与 combined 的小规模机制对照。

### Current Stage 3 status

The current-version single-scope and Held-out four-scope Sessions completed SQL uptake. The latest DeepSeek single-scope and four-scope reruns delivered real `image/png` blocks to the Agent, with pixel hashes matching PNGs and sidecars; their ledgers are [`image_read_finish_uptake_deepseek_20261125T054326Z.md`](../../reports/acceptance/stage3/image_read_finish_uptake_deepseek_20261125T054326Z.md) and [`multiscope_uptake_deepseek_20261125T064521Z.md`](../../reports/acceptance/stage3/multiscope_uptake_deepseek_20261125T064521Z.md). DeepSeek also natively read all 31 distinct PNGs under the Stage 3 acceptance report tree across 13 Case IDs; ten additional pixel-block hashes are recorded in [`visual_additional_native_read.json`](../../reports/acceptance/stage3/visual_additional_native_read.json). DeepSeek has since natively read one overview for each of the 75 Cases with matching pixel/PNG/sidecar hashes; event labels remain difficult to identify in 67/75 observations; this is a documented overview limitation, while overview-layout and representative focus-readability criteria are met. Budget-exhaustion continuation in the same Agent Session also remains open because the public Launcher closes the exploration Agent. A matched DeepSeek Basic/Perfetto control was attempted, but both Basic Evaluates failed correctness and the Perfetto arm was withheld; no performance effect is established. A later DeepSeek read-only Finish smoke (`20261125T105116Z_bc6ded5062f9`) completed one Profile, four successful query/render calls, native PNG read, unchanged-Candidate Evaluate (`1222.219 us`) and independent Finish (`1220.5495 us`); this validates baseline correctness and uptake, not a paired performance effect.
