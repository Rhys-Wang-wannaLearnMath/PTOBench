# PTOAnalyzer Stage 6：基于 12 个 Basic held-out 真实轨迹的收尾修缮

> 状态：已完成（2026-11-18）。本阶段只更新 Analyzer、测试和离线报告；未修改 PTOBench 公共代码，也未启动 Agent、Profile、evaluate、finish 或 NPU Session。

## 1. 目标

Stage 4 已完成九个只读 Tool 的基础实现和资源修缮，Stage 5 已完成 Basic + Wiki + PTOAnalyzer 的 Mode 接入。现在 `case_selection/held-out_12` 中的 12 个 Basic 真实优化 Session 也全部结束，因此 Stage 6 不再依赖少量示例或等待中的 Case，而是用完整的 Basic held-out 轨迹检查 PTOAnalyzer 在真实候选变化、多种任务形态和多卡记录下的行为。

本阶段要完成四件事：

1. 建立 12 个 Basic held-out Session 的只读 Profile 清单，并确认每个 `combined` Profile 的身份、产物和来源完整性。
2. 用这些真实 Profile 检查九个 Tool 的解析、分组、跨 rank/dispatch 关联、分页、来源引用和摘要表达；只修复有真实证据支持的问题。
3. 同时修缮独立 PTOAnalyzer（`modes/ptomni/pto_analyzer`）和 Basic Wiki Mode 内的复制体（`modes/basic_wiki-tool/pto_analyzer`）。独立版本是功能源头；复制体必须保持九个 Tool 的核心语义和契约，但允许为 Mode 的导入、Profile Broker、socket/bridge、错误转换和调用记录做工程化适配，不要求字节级一致。
4. 通过 CPU 回归和离线回放确认两份 Analyzer 的只读边界、事实输出和归档不变性。

本阶段保持 PTOAnalyzer 的定位：整理和聚合 Profile 中的事实，保留来源和限制。不得新增瓶颈结论、严重度、置信度、预计加速比或自动优化处方。Profile 的变化可以被客观记录，但不能单独证明性能因果；正确性和 Clean Latency 仍以 PTOBench 的 `evaluate`/`finish` 记录为准。

## 2. 当前输入范围

### 2.1 Basic held-out 主样本池

当前 12 个 Basic Session 均已完成，实际盘点得到 59 个 `profile` 事件、382 个 `evaluate` 事件和 12 个 `finish` 事件。这里的数字是盘点值，不等于所有 Profile artifact 都自动通过校验；执行任务时应重新从 canonical manifest 和 Session/Event index 读取，并逐事件判断是否纳入。

| Case | 主要覆盖 | 当前 Profile 事件数（盘点值） |
|---|---|---:|
| `qwen3_14b.topk_select_k1` | 单卡 selection、计算/数据流/调度混合机制 | 5 |
| `deepseek_v4.moe_combine_flash` | 单卡 reduction/indexing | 9 |
| `qwen3_14b.greedy_sample` | 单卡 reduction/selection 与高迭代轨迹 | 5 |
| `deepseek_v4.moe_ep_ep2_pro` | 2 卡 MoE、rank/dispatch 组织 | 3 |
| `deepseek_v4_flash_dspark.prefill_indexer_flash` | 单卡 Indexer、Tile/Buffer/Compute | 4 |
| `deepseek_v4_flash_mtp.prefill_swa_demo` | 多阶段 attention、弱信号和限制表达 | 2 |
| `deepseek_v4.moe_ep_ep4_flash` | 4 卡 MoE、依赖和任务分布 | 2 |
| `deepseek_v4.decode_sparse_attn_flash` | Sparse Attention、依赖和任务粒度 | 7 |
| `deepseek_v4.decode_indexer_pro` | Decode Indexer、多候选变化 | 8 |
| `deepseek_v4_flash_dspark.moe_flash` | 多卡 MoE 子图和综合证据 | 5 |
| `qwen3_14b.prefill_fwd` | 模型级 prefill、综合 Profile 结构 | 4 |
| `deepseek_v4_flash_dspark.dspark_prefill_pro` | 2 卡模型级、多机制交互 | 5 |

以上数量只是当前盘点结果；若 Session index 后续修正，manifest 以实际可验证事件为准。正式回放覆盖所有通过完整性检查的 Basic `combined` Profile，而人工深审至少覆盖每个 Case 的首个、中间（存在时）和最后一个成功 Profile。

### 2.2 CANNBot 补充样本

现有 `qwen3_14b.topk_select_k1` 的 CANNBot 真实 Session作为补充对照，用来检查不同 Mode/轨迹的输入边界。CANNBot 不需要补齐 12 个 Case，也不是 Stage 6 启动条件；除非 Basic 数据暴露出仅靠 Mode 差异无法确认的问题，否则不新增 CANNBot 或 NPU 运行。

### 2.3 事件纳入规则

- 只纳入完成态、身份可验证、`profile_strategy=combined`、具备 artifact index 的事件。
- Candidate hash/diff、设备/rank、编译配置、软件版本和 Profile 产物必须能关联到同一事件；不能关联的记录保留拒绝原因。
- 失败、取消、运行中或产物不完整的事件可以作为错误处理测试输入，但不能进入“工具正确输出”的统计。
- 以 PTOBench Session/Event/Artifact index 为唯一入口，不扫描目录猜测“最新”产物，也不从 Agent 工作区替代受保护归档。
- 不复制大型原始 Profile；只生成轻量 manifest、工具矩阵和回放摘要，原始归档保持只读。

## 3. 九个 Tool 的真实审查范围

### Compute

- `compute_mapping_check`：检查 dispatch、program、callable 和 config 是否按事件、rank、build 正确隔离；未经验证的源码关联继续明确标记。
- `compute_unit_activity`：检查 PMU 记录的 core type、rank、dispatch、单位、空值和重复项；不把计数直接解释为 Compute bottleneck。
- `compute_task_share`：只在同一 dispatch 且身份关联通过时聚合 task/callable/AICore；未关联记录保留原因，不强行拼接不同来源的 ID。

### Dataflow

- `tile_access_check`：保留 Tile-access Hint 的类别、原文、位置和重复项；不把编译器提示改写成确定收益。
- `buffer_pressure_check`：保留 MemoryReuse Hint 和 Scope 原始字段、来源及缺失信息；不把静态 Scope 计数说成运行时容量压力。
- `tile_memory_allocation_summary`：按产物、函数、memory space、allocation op 和来源行汇总编译期分配请求；不把静态请求之和解释为峰值占用、spill 或瓶颈。

### Schedule

- `dependency_path_check`：按 rank/dispatch 保留 task、node、edge、深度和缺失端点；摘要和分页必须无重无漏。
- `dispatch_gap_check`：只在同核、同身份、时间覆盖满足条件时保留正向区间间隔；不能配对时返回无观测及限制说明。
- `task_distribution_check`：按 rank/dispatch/core 保留 AICore 记录、task token 和周期；不由数量或周期总和推断负载均衡。

`pipeline_overlap_check` 不恢复。现有采集结果没有可配对的 Compute/MTE runtime 起止区间，PMU 汇总计数和编译 Pass 时间不能替代该证据。

## 4. 两份 Analyzer 的修缮关系

### 独立版本：`modes/ptomni/pto_analyzer`

这是功能源头。真实轨迹暴露的解析、聚合、分页、来源和缺失语义问题，优先在这里修缮，并补最小 CPU 行为测试。独立版本不得引入 Basic Wiki 专用的 Broker/socket 依赖，也不得改变 PTOBench 公共接口。

### Basic Wiki 复制体：`modes/basic_wiki-tool/pto_analyzer`

这是 Basic Wiki Mode 的可运行副本。每次独立版本修缮后，必须检查并同步核心行为、九个 Tool 名称、权限、输入/输出事实字段、来源覆盖和限制语义。复制体可以独立修改以下接入细节：

- Mode 内的 import/package 路径；
- `ProfileRef` 到 Mode Broker/Session 的适配；
- socket/bridge 的参数和返回包装；
- 错误转换、调用记录和资源清理；
- 复制体专用测试与 manifest。

验收采用“核心契约和关键 observations 一致 + 接入差异有记录”，不再要求全部 Python 文件字节级一致。复制体的适配不能反向污染独立 Analyzer，也不能把 Mode 专用字段伪装成 Profile 事实。

## 5. 允许和禁止的改动

允许修改：

- `modes/ptomni/pto_analyzer/` 的 parser、toolset、diagnostics 和必要的 CPU 测试；
- `modes/basic_wiki-tool/pto_analyzer/` 的核心同步和 Mode 接入适配；
- 两份 Analyzer 的 README、manifest、离线回放和 Stage 6 报告；
- 为真实问题添加最小、可复现的 fixture。

禁止或不在本阶段解决：

- PTOBench evaluator、Runner、Collector、公共 Pi 接口和公共 Mode；
- 新的采集字段、新的 Tool、Profile diff API、自动 Profile 选择器或硬件预算逻辑；
- `pipeline_overlap_check` 的恢复；
- 统一严重度、根因置信分、评级、自动推荐或 Agent 优化策略；
- 为了产生代码差异而重写已经被真实数据证明正确的逻辑；
- 新的 Agent/NPU/Profile/evaluate Session（除非另行授权并单独记账）。

## 6. 完成定义

Stage 6 只有同时满足以下条件才算完成：

1. 12 个 Basic Case 的可用 `combined` Profile 都有轻量 manifest，CANNBot 补充 Session 单独标注；拒绝和缺失原因可追溯。
2. 九个 Tool 在 12 Case 的真实 Profile 池中都有回放记录；Compute、Dataflow、Schedule 都覆盖单卡和多卡/多候选输入中的可用范围。
3. 发现的问题能由原始 artifact 和最小输入复现；没有证据的问题记录为无需修改或采集限制。
4. 独立 Analyzer 的每个实际修缮都有针对性 CPU 测试；复制体有对应的核心契约测试和必要的 Mode 接入测试。
5. 两份 Analyzer 的离线回放能对比工具名、权限、核心 observations、来源覆盖和限制语义；允许接入层包装不同，但不能无故改变事实结果。
6. 原始 Profile/artifact index 哈希不变，新增硬件动作数为 0；报告明确 `ptobench_cli_invoked=false` 和 `npu_accessed=false`。
7. 报告区分解析正确性、证据完整性、摘要可读性和 Agent 是否采用结果，不把 Tool 调用次数或 Profile 变化当作优化效果证明。

## 7. Stage 6 执行结果

- 12/12 Basic Session 的 59 个 Profile event 已逐事件核验并全部纳入；先前排除的 6 个事件经 event_seq 保护根复核，508/508 个索引文件哈希通过。旧排除原因是将保护根错误绑定到 attempt_id。既有 CANNBot 补充样本 6/6 纳入。
- 九工具基线、每 Case 首/中/末深审、双版本全样本离线回放及受控分页证据见 [工具矩阵](../../reports/stage6_tool_matrix.md)、[manifest](../../reports/stage6_profile_manifest.json)、[独立报告](../../reports/offline_replay_stage6_20261118.json)、[Basic Wiki 副本报告](../../../../basic_wiki-tool/reports/stage6/offline_replay_stage6_20261118.json) 和 [最终审阅](../../reports/stage6_review.md)。
- 唯一修缮是 Dispatch Gap merged-trace 计数在同一 ToolSession 的分页缓存。两个 Analyzer 版本的 585 个核心 Tool 结果完全相同；其他 Compute/Dataflow/Schedule 核心逻辑和 Mode adapter 无需调整。
- 65 个 Profile artifact index hash 前后不变，65 个可验证 Profile 的 14,752 个索引文件逐项匹配 index 与 protection manifest。`ptobench_cli_invoked=false`、`npu_accessed=false`、`hardware_actions_added=0`。
