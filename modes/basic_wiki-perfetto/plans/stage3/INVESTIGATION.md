# Stage 3 现状调查：SQL、泳道图与 Mode 适配

调查日期：2026-11-23。本文只整理现状和规划依据；本轮没有修改工具实现，也没有运行 Profile、Evaluate 或 Agent 实验。

## 结论先行

现有 Formal 60 的 combined Profile 足以作为 PTOmni/Perfetto 适配的主要离线样本池：Stage 5 覆盖审计确认 60/60 个正式 Case 都有与 canonical starting Candidate 匹配的可用 Profile，索引到 203 份 `chip_swimlane_records.json`。这些数据可以用来检查实际 trace 结构、scope 发现、SQL 查询、泳道图渲染、多卡呈现和工具间身份传递，不必重新采集 60 个 Case。

但“原始数据齐全”不等于“60 个 trace 都已由当前 Perfetto 工具成功转换并回放”，更不等于已证明 Agent 使用工具后优化效果会提升。应先做离线数据盘点和分层回放，再判断哪些输入缺口需要补充；只有离线结果无法覆盖的问题才追加 Profile 或 Agent 试验。

## 已有证据

- [`selected_coverage_audit.json`](../../../basic_wiki-tool/reports/stage5/evidence/selected_coverage_audit.json) 记录 Formal 60 与 Held-out 15，共 75/75 个 Case 有 canonical Candidate 匹配的 combined Profile，0 个采集失败、0 个待补采。硬件动作仍以对应 Session/Event 为准，该审计只证明覆盖情况。
- Formal 60 的 203 份泳道记录按 Case 分布为：11 个 Case 各 1 份、22 个各 2 份、17 个各 4 份、10 个各 8 份。Formal 多卡覆盖包括 1、2、4、8 卡；另有 2 卡但 4 份 trace 的 dispatch 案例。
- Held-out 15 中有 24 份泳道记录：10 个单 trace、3 个双 trace、2 个四 trace。可在工具设计冻结后作独立回放验证。
- Stage 2 已验证 SQL 查询、时间窗渲染、SQL Debug Slice Track 和 Pi 原生读图可以在同一 Profile/scope/Trace hash 上协同；单卡真实 Case 的概览图适合看整体布局，事件名称需要聚焦时间窗和 SQL 高亮才能读清。
- Stage 2 的真实 uptake Session 有 4 次成功 `perfetto_query`、1 次成功 `render_swimlane`，并在首次编辑前读过 PNG。但在线 render 没有使用 SQL 高亮；后续 transcript 大量使用 Bash 搜索和读取编译产物。现有报告能证明工具被调用和图像被读取，不能证明查询/泳道证据改变了 Agent 的具体优化方向或减少无效尝试。
- Stage 2 的单卡成功不覆盖多 trace。已有 Held-out 会话记录过缺 scope 或错 scope 导致的连续失败；因此不能只改善 SQL 语法或图片尺寸，还要让 Agent 能发现并稳定选择正确的 trace。

可以直接复核的 Stage 2 证据：[`uptake_trial.md`](../../reports/acceptance/stage2/uptake_trial.md)、[`compact_viewport_live_check.md`](../../reports/acceptance/stage2/compact_viewport_live_check.md)、[`offline_tool_flow.json`](../../reports/acceptance/stage2/offline_tool_flow.json)、[`diagnosis.md`](../../reports/acceptance/stage2/diagnosis.md) 和新增的 [`stage2_multiscope_failure_archive.md`](../../reports/acceptance/stage3/stage2_multiscope_failure_archive.md)。Held-out 多 scope 失败的 request/result 路径已加入 Task 1 审计；这些是历史运行记录，不应与当前 15-case Profile coverage 或当前 digest replay 混为一谈。Held-out 12-case Basic/Perfetto paired subset 也要与 15-case Profile coverage 区分。

## 当前边界与待修缮点

| 部分 | 当前行为 | Stage 3 要处理的问题 |
|---|---|---|
| Trace/scope 选择 | `TraceService.open()` 一次处理一个 scope；多 trace Profile 必须由调用者提供 opaque scope ID；没有可供 Agent 先查看的 scope 清单。 | 两个 Tool 都应提供或引用同一份清晰的 Profile trace 清单，显示可验证的 rank/device/dispatch/capture 标签、来源记录和 scope ID。元数据不足时明确标为未知，不从文件顺序猜身份。 |
| Perfetto SQL | 只读 SQL 子集、返回行数/截断标记和 Profile/scope/hash；单次最多 1000 行；Trace Processor 使用一个活动 session，切换 scope 会关闭之前的 session。 | 让 schema/event 发现、跨 scope 的重复分析、排序/截断、错误反馈更适合真实多卡 Case；测量冷启动、scope 切换、查询和大结果成本后再决定是否需要缓存或批处理。 |
| 泳道图 | 一次渲染一个 trace；固定 1280×720；支持绝对时间窗、轨道名称展开、SQL 高亮和显示范围回读。轨道选择当前使用名称模式，可能遇到重复名称或近似匹配。 | 让 overview 与 focus 两种用途都可读；轨道名重复/缺失、事件密集、轨道过多、同 rank 多 dispatch 等情况要有明确反馈；不同 trace 不得未经时钟验证拼成一条时间线。 |
| SQL ↔ 图像 | 已有 Profile ID、scope ID、trace hash 的基本交接。SQL 结果有 query hash 和截断状态；render 结果另有 Case、Candidate hash 前缀、请求/显示时间窗、轨道与图像 hash。两侧字段目前不完全对称，query 没有 Candidate 身份。 | 建立对称的 Profile/Candidate/scope/hash/时间窗和截断/高亮交接；让 Agent 可核对查询结果与图像，而不是仅凭两个工具分别成功就拼接证据。 |
| Mode 的证据使用 | 两个 Tool 已接入 Pi；Stage 2 首轮查询→概览→读图已通过。`instructions.md` 强调通用优化流程并允许继续直接读原始资料；prompt 中没有要求把观察对应到待验证的优化假设。真实 Session 后续大量回到 Bash 搜索编译产物。 | 将 Perfetto 用在其擅长的 Runtime 时间线问题，将 Compiler/PMU 等问题路由到原始产物；指导 Agent 用少量查询形成可复核的事实→待测假设→验证方式，记录选择不使用某类证据的具体原因。 |
| Candidate/Profile 生命周期 | Stage 2 实验在一次 baseline Profile 后进行优化和 Evaluate；工具证据主要描述 baseline trace。若之后没有对编辑后的 Candidate 重新 Profile，就不能将新旧 Candidate 的 trace 差异作比较。 | 指引 Agent 区分 baseline 性能轨迹和当前 Candidate 轨迹；只有假设需要 Runtime 时间线验证且预算允许时，才申请当前 Candidate 的 combined Profile，并将额外硬件动作记入账本。`evaluate` 仍是正确性与 Clean Latency 的权威来源。 |
| Hardware-action 生命周期 | `compact_viewport_live_check.md` 记录 action budget=1 时 Profile 用尽预算，Launcher 在只读 SQL/render/read 前关闭 Session；Smoke 配置后来保留一个不用的硬件槽位。 | 将只读工作流能否在预算耗尽后继续列为 Mode 验收；不能只在 Prompt 里假设 SQL/render 可以运行。 |
| Tool 注册与实际采用 | 早期 pilot 注册了 Tool 却没有模型调用；Stage2 后续 uptake 才有实际调用。 | 验收必须区分 Skill、schema 注册、model-issued call、Broker 成功、image read、证据用于决策六层。 |

相关实现入口：`perfetto_query.py`、`trace_service.py`、`renderer.py`、`ui_runtime.py`、`perfetto_manifest.json`、`prompt.py`、`instructions.md` 和 `knowledge/perfetto/`。

具体实现特征：scope ID 当前由原始相对路径的 SHA-256 前缀构造，因此稳定但对 Agent 不可读；query 回执返回 Profile event/scope/Trace hash/query hash，却没有 Candidate digest；render 回执有 Candidate SHA 前缀。Query 有最大 1000 返回行和 32 KiB payload，Trace Processor 另有 query timeout 和 8 GiB address-space 限制；这些分别作用于返回、执行和进程资源，不是同一种“结果数量上限”。Renderer 当前固定 1280×720，最多接受 32 个 track 名称并请求 UI 展开，再回读实际显示范围。实现前应以真实 trace 成本和读图任务为依据再决定是否改限额。

## 多卡证据的解释规则

1. 一个 Profile 可以包含多个转换 scope；每个 scope 可能对应不同 device/rank，也可能对应同一 rank 的多个 dispatch/capture。它们不能默认视为同一条连续 trace。
2. 先以原始 Profile 路径、稳定 hash 及可信元数据建立 scope 标签；只有源数据确实提供 rank/device/dispatch 身份时才展示该标签。
3. SQL 逐 scope 查询并列比较是默认路径。只有源数据和转换器证明时间基准、捕获范围可比时，才做跨 scope 的绝对时间合并或 overlap 结论。
4. 泳道图默认逐 scope 渲染。若做多图并排对照，应标注各自的 Profile、scope 和时间原点；不得通过图像排列暗示时钟已同步。
5. `combined` 表示同一 PTOBench Profile 请求包含多类原始产物，不意味着 Perfetto trace 覆盖 Compiler/PMU，也不意味着各采集内容共享同一时间窗口。

## 本轮适用范围

Stage 3 先完善现有两个 Tool 和 Mode 内的协作，不默认增加第三个工具。若实测表明 scope 清单、结果分页或多图对照无法用当前两个接口清晰表达，再在设计评审中决定是否扩展接口。实现工作仅限 `modes/basic_wiki-perfetto/`；PTOBench 公共 CLI/锁、PTOAnalyzer 和其他 Mode 不在本阶段范围。

## 对 Stage 2 的解释边界

Stage 2 已通过“工具链是否可用”的验收，但它还不是“工具是否改善 Agent 优化效率”的证据。Stage 3 必须分别测量：调用成功、数据/图像被正确读取、证据被用于形成候选假设、假设经 Evaluate/Profile 验证、无效工具调用和 wall-clock/硬件动作成本。只报告调用次数或最终延迟，不能证明 SQL 和泳道图各自的贡献。
