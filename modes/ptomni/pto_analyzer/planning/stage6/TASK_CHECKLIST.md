# PTOAnalyzer Stage 6 任务清单

> 状态：已完成。执行使用现成 12 个 Basic held-out 优化 Session 和 1 个既有 CANNBot 补充 Session；全程离线，不启动新 Agent 或 NPU Session。结果见 [`stage6_review.md`](../../reports/stage6_review.md)。

## 约束

- 主样本为 `case_selection/held-out_12/cases.csv` 中的全部 12 个 Basic Case。当前 Session 清单显示 12/12 完成，共有 59 个 `profile` 事件；最终纳入数以重新校验后的 `combined` Profile artifact 为准。
- 使用已有 CANNBot `qwen3_14b.topk_select_k1` Session 作补充对照，不要求 CANNBot 覆盖其他 Case，也不因此新增 Session。
- 两个修缮目标都属于本阶段：独立源头 `modes/ptomni/pto_analyzer/` 和接入副本 `modes/basic_wiki-tool/pto_analyzer/`。副本可做 Mode 专用工程适配，核心 Tool 契约和事实语义应基本一致；不要求字节级一致。
- 不改 PTOBench 公共代码，不恢复 `pipeline_overlap_check`，不新增 Tool、采集字段、评级/根因结论、Profile diff API 或硬件权限。
- 只用 Profile 事实做整理和客观对比。`evaluate`/`finish` 只用于核实候选正确性和 Clean Latency；不由 Profile 变化声称因果收益。
- 原始 Session/Profile 只读；所有回放离线执行，新增硬件动作数应为 0。

## Task 0：冻结 12 个 Session 的输入清单

**描述：** 从 held-out canonical 清单及 Session/Event/Artifact index 读取全部 12 个 Basic Session，并核实现有 CANNBot 补充 Session。逐个 Profile event 检查状态、`combined` 模式、Candidate 身份、设备/rank、artifact index 和来源完整性，产出轻量 manifest。

**验收标准：**

- [x] 12 个 Basic Case 都有明确状态；每个 Profile 事件标注纳入或排除及原因，不把 Session 完成等同于所有 Profile 均可用。
- [x] manifest 记录 Case、Mode、Session/Event ID、Candidate hash（及可用 diff）、设备/rank、配置/版本、artifact index 与完整性状态。
- [x] 不复制大 Profile，不扫描目录猜测最新事件；CANNBot 记录单独标注。

**验证：** 与 `heldout_manifest.csv`、Session `events.jsonl` 和各 artifact index 交叉核对；统计 Profile 事件数、可用数、排除数和重复项。

**依赖：** 无。

**文件/产物：** `modes/ptomni/pto_analyzer/reports/stage6_profile_manifest.json`。

**预计范围：** 小（只读审计与一个轻量报告）。

## Task 1：建立九个 Tool 的真实输入/输出问题矩阵

**描述：** 先用当前版本回放 Task 0 中所有可用 Basic `combined` Profile 的九个 Tool 摘要，记录真实 artifact、原始字段、observations、单位、来源覆盖、分页和限制。CANNBot 样本用于补充检查 Mode/轨迹差异。人工深审每个 Case 的首个、中间（若存在）和最后一个可用 Profile。

**验收标准：**

- [x] 九个 Tool 均有真实 Profile 回放记录；问题分别归为解析、身份/关联、聚合、分页、来源覆盖、摘要表达或采集能力限制。
- [x] 每个 Case 至少抽查首/中/末 Profile；对多 rank、重复记录、缺失文件和失败事件单独记录，不能把缺失当零。
- [x] 只把能由原始 artifact 重现的问题列为修缮项；无问题的 Tool 记录无需修改。

**验证：** 人工对照原始文件与 Tool 输出；高基数分页至少抽查首、中、末页及一次完整遍历；记录来源路径和输入身份。

**依赖：** Task 0。

**文件/产物：** `modes/ptomni/pto_analyzer/reports/stage6_tool_matrix.md`、`modes/ptomni/pto_analyzer/reports/offline_replay_stage6_baseline.json`。

**预计范围：** 中（真实数据审查与只读回放）。

## Checkpoint A：修缮范围冻结

- [x] 12 个 Case 的可用/不可用 Profile 数量和拒绝原因清楚。
- [x] 每个拟修问题都有可复现 artifact 与具体 Tool 输出证据。
- [x] 任何没有真实证据支持的重构或新功能都从实施范围排除。

## Task 2：修缮独立 Analyzer 的 Profile 身份与共享数据契约

**描述：** 针对 Task 1 证明的问题，修复 Profile 事件绑定、来源引用、缺失/损坏数据表达或共享输出契约。这里是独立 PTOAnalyzer 的共用入口，不加入 Basic Wiki Broker/socket 依赖。

**验收标准：**

- [x] `ProfileRef`、Session/Event 身份和 artifact 来源之间的关联经真实归档核实；身份不完整时明确保留限制。
- [x] 仅修真实暴露的共享解析/数据契约问题；九个 Tool 的只读权限和事实型返回边界不变。
- [x] 每个修复都有最小 CPU 回归测试；没有真实缺陷时记录无需修改。

**验证：** 运行相关 `modes/ptomni/pto_analyzer/tests`；用原始最小 artifact 重现修复前后差异。

**依赖：** Checkpoint A。

**文件可能涉及：** `profile.py`、`toolset.py`、`diagnostics/common.py`、对应测试。

**预计范围：** 小至中（只限于实际发现的公共契约问题）。

## Task 3：审查独立 Compute Tools

**描述：** 检查并修复 `compute_mapping_check`、`compute_unit_activity`、`compute_task_share` 在 12 Case 的多候选和可用多 rank 数据中的真实问题。

**验收标准：**

- [x] mapping、PMU 和 task share 按已验证的 build/rank/dispatch 身份分组；未经验证的关联仍标示为不可关联。
- [x] 单位、重复项、空字段及未关联原因可由原始 artifact 复核；不输出 bottleneck 或利用率结论。
- [x] 每个实际修缮有黑盒 CPU 测试；未发现缺陷时只写回放证据。

**验证：** 对照单卡与多卡/多候选真实 Profile；运行 Compute 定向测试及独立 Analyzer 回归。

**依赖：** Task 2。

**文件可能涉及：** `diagnostics/compute.py`、`diagnostics/common.py`、Compute 测试。

**预计范围：** 小至中。

## Task 4：审查独立 Dataflow Tools

**描述：** 检查 `tile_access_check`、`buffer_pressure_check` 和 `tile_memory_allocation_summary` 对 Hint、Scope 和编译期 allocation 产物的解析、分组与来源表达。

**验收标准：**

- [x] Tile Hint、MemoryReuse/Scope 和 allocation request 的原始值、单位、产物/rank 分组与来源可追溯。
- [x] 不把静态 allocation 之和解释为运行时峰值、容量压力、spill 或瓶颈；不把 Scope 数值变成未经支持的结论。
- [x] 每个实际修缮有最小 CPU 测试；真实 Profile 与独立复算相符，本领域无需代码修缮。

**验证：** 使用至少一个单卡与一个多卡 Profile；将 allocation 汇总独立复算并与 Tool 输出核对；运行 Dataflow 定向测试。

**依赖：** Task 2。

**文件可能涉及：** `diagnostics/dataflow.py`、`diagnostics/common.py`、Dataflow 测试。

**预计范围：** 小至中。

## Task 5：审查独立 Schedule Tools

**描述：** 检查 `dependency_path_check`、`dispatch_gap_check` 和 `task_distribution_check` 的多 rank 边界、dispatch/core 分组、数据缺失语义、资源使用和分页。

**验收标准：**

- [x] task/edge/gap/distribution 不会跨 rank、dispatch 或身份边界误合并；不满足关联条件时保留无观测和限制。
- [x] 高基数摘要和分页无重无漏；Task/周期的整理不被表述为负载均衡或瓶颈结论。
- [x] 一项有真实高基数 Profile 证据的 `dispatch_gap_check` 计数缓存修缮有 CPU 回归；不因缺少 Compute/MTE 区间恢复 `pipeline_overlap_check`。

**验证：** 用单卡、2 卡和 4 卡真实轨迹核对；检查分页首/中/末页与完整遍历；运行 Schedule 定向测试。

**依赖：** Task 2。

**文件可能涉及：** `diagnostics/schedule.py`、必要的共享解析代码、Schedule 测试。

**预计范围：** 中（依赖图和多 rank 数据可能有较大输入）。

## Checkpoint B：独立 Analyzer 稳定

- [x] Task 2–5 的每个修改都由真实数据问题驱动，并有对应 CPU 测试。
- [x] 独立 Analyzer 的现有完整 CPU 测试通过。
- [x] 对独立 Analyzer 的修缮清单和预期核心契约已冻结，作为复制体同步基准。

## Task 6：同步 Basic Wiki 复制体的核心 Compute/Dataflow/Schedule 行为

**描述：** 将独立版本中实际修复的九个 Tool 核心行为同步到 `modes/basic_wiki-tool/pto_analyzer`。允许必要的 Mode 本地适配，但不以文件字节相同作为目标。

**验收标准：**

- [x] 复制体保留相同九个 Tool 名称、只读权限、核心事实字段、单位、来源覆盖和限制语义。
- [x] 对相同 ProfileRef/真实归档，关键 observations 与独立版本一致；差异仅在明确记录的 Mode 包装/接线层。
- [x] Basic Wiki 副本的 Mode-specific import、Broker/socket 与调用记录逻辑仍能工作；这些适配不反向依赖或污染独立版本。

**验证：** 对相同的多 Case Profile 输入分别运行两份 Analyzer，比较 canonical 核心结果；运行副本对应的 CPU/adapter 测试。

**依赖：** Checkpoint B。

**文件可能涉及：** `modes/basic_wiki-tool/pto_analyzer/diagnostics/{compute,dataflow,schedule}.py`、复制体测试、`analyzer_manifest.json`。

**预计范围：** 中（有条件的同步与适配）。

## Task 7：修缮 Basic Wiki 专属 Profile/Tool 接入适配

**描述：** 使用 Basic held-out 真实事件和现有 Mode 集成记录检查副本如何从授权 Profile 取得输入、如何包装 Tool 结果以及如何记录错误/调用。只处理接入层问题，不改变独立 Analyzer 的业务核心。

**验收标准：**

- [x] ProfileRef 到 Mode Broker/Session 的身份、授权和 artifact 读取边界正确；拒绝事件不会被当成成功 Profile。
- [x] socket/bridge 的返回和错误适配能表达完整结果与限制，不截断摘要或把异常转换成伪造的空数据。
- [x] Tool 调用记录、服务清理和 Mode manifest 反映当前接入版本；不要求复制体源码字节级一致。

**验证：** 对有效、无效、缺失 ProfileRef 和工具异常运行 adapter/bridge 测试；确认仅注册现有九个只读 Tool。

**依赖：** Task 6。

**文件可能涉及：** `modes/basic_wiki-tool/analyzer_adapter.py`、`tools.py`、`bridge/pi_analyzer.ts`、Mode 测试、`analyzer_manifest.json`。

**预计范围：** 小至中（仅有真实接入问题时）。

## Checkpoint C：两份实现语义对齐

- [x] 九个 Tool 的名称、权限和核心结果契约一致。
- [x] Mode 专属差异有简短清单，确认它们只承担接入职责。
- [x] Basic Wiki 复制体的测试通过；不使用字节级目录 diff 作为唯一验收标准。

## Task 8：双版本全样本离线回放

**描述：** 对 Task 0 纳入的全部 Basic Profile 事件运行独立 Analyzer 和 Basic Wiki 复制体，并对现有 CANNBot 补充样本运行适用的核心分析。保留精简结果而不是复制大型原始产物；高基数明细只对代表性 Profile 做受控分页验证。

**验收标准：**

- [x] 九个 Tool 都有 12 Case 的真实 Profile 回放覆盖统计；每个纳入/拒绝事件均可追溯。
- [x] 两份 Analyzer 的核心 observations、source coverage、限制和分页结果完成对照；接入层包装差异单独列出。
- [x] Profile/artifact 归档哈希前后不变，`ptobench_cli_invoked=false`、`npu_accessed=false`、`hardware_actions_added=0`。

**验证：** 独立复算至少一项 Compute、Dataflow 和 Schedule 聚合；检查 JSON 报告身份与 manifest 一致；不运行 NPU。

**依赖：** Checkpoint C。

**文件/产物：** `modes/ptomni/pto_analyzer/reports/offline_replay_stage6_<date>.json`、`modes/basic_wiki-tool/reports/stage6/offline_replay_stage6_<date>.json`、`modes/ptomni/pto_analyzer/reports/stage6_review.md`。

**预计范围：** 中（全样本离线计算；不含新硬件实验）。

## Task 9：必要回归、归档不变性和 Stage 6 收尾

**描述：** 运行两份实现各自的必要测试，审阅真实问题与修缮记录，完成最终报告并将 Stage 6 规划状态改为完成或列出明确剩余限制。

**验收标准：**

- [x] 独立 Analyzer 完整 CPU 测试和 Basic Wiki Mode/adapter/bridge 相关测试通过。
- [x] 测试覆盖每项实际修缮；不添加与行为无关的实现细节断言。
- [x] 报告区分代码缺陷、数据限制、摘要可读性和 Agent 是否采用结果；不声称 Analyzer 提升优化效果。

**验证：** 至少运行 `python -m pytest modes/ptomni/pto_analyzer/tests -q` 和 `python -m pytest modes/basic_wiki-tool/tests -q`，再运行 `git diff --check`；复核原始 artifact 哈希和硬件动作账本。

**依赖：** Task 8。

**文件/产物：** 独立/复制体测试、`stage6_review.md`、Stage 6 README 和规划索引。

**预计范围：** 小至中。

## Checkpoint D：Stage 6 完成

- [x] 全部 12 个 Case 的可用 Profile 已覆盖，排除原因已报告。
- [x] 独立 Analyzer 与 Basic Wiki 复制体均完成修缮/审查和必要验证。
- [x] 无新增 Agent/NPU Session、无新增硬件动作、原始归档未变。
- [x] 规划、manifest、测试结果和 Stage 6 报告相互一致。
