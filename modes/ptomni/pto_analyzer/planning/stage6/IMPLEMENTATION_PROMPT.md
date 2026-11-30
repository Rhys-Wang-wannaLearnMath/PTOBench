# Stage 6 执行 Prompt

请按以下规划执行 PTOAnalyzer Stage 6。目标是使用已经完成的 12 个 Basic held-out 真实优化 Session，收尾修缮九个只读 Tool，并同时维护独立 Analyzer 与 Basic Wiki Mode 内的 Analyzer 副本。

## 先读这些文件

1. `modes/ptomni/pto_analyzer/planning/stage6/README.md`
2. `modes/ptomni/pto_analyzer/planning/stage6/TASK_CHECKLIST.md`
3. `modes/ptomni/pto_analyzer/README.md`
4. `modes/ptomni/pto_analyzer/planning/README.md`
5. `case_selection/held-out_12/cases.csv`
6. `held_out_data/exp_plans/heldout_manifest.csv`
7. Stage 4/5 报告以及 12 个 Basic Session 的 `session.json`、`events.jsonl` 和 artifact index

## 必须遵守的范围

- 不启动新的 Agent、Profile、evaluate、finish 或 NPU Session；Stage 6 使用已有 12 个 Basic held-out Session 的离线产物。
- 重新盘点全部 12 个 Basic Case。当前已知 12/12 Session 完成、约 59 个 Profile 事件；不要硬编码这个数量，按实际 `combined` artifact 完整性决定纳入集合。
- 现有 CANNBot `qwen3_14b.topk_select_k1` 只作为补充样本，不要求新增 CANNBot 运行。
- 先完成只读 manifest 和当前版本工具矩阵，再改代码。不要扫描目录猜最新 Profile，不要复制大型 Profile。
- 先修 `modes/ptomni/pto_analyzer/` 独立版本；然后同步检查 `modes/basic_wiki-tool/pto_analyzer/`。复制体可以为 Mode import、Profile Broker/Session、socket/bridge、错误转换和调用记录做工程化适配，不要求字节级一致，但九个 Tool 的名称、权限、核心事实字段、来源覆盖和限制语义必须基本一致。
- 不修改 PTOBench evaluator、Runner、Collector、公共 Pi 接口或公共 Mode；不恢复 `pipeline_overlap_check`，不增加新 Tool、采集字段、评级、根因结论、自动推荐或 Profile diff API。
- 只输出 Profile 中可追溯的事实、聚合、对比和限制。不要把 Profile 变化写成因果收益或瓶颈证明；正确性和 Clean Latency 仍以 `evaluate`/`finish` 为准。

## 执行顺序

1. 按 Task 0 生成 `reports/stage6_profile_manifest.json`，列出 12 个 Basic Case 的每个 Profile event 的纳入/拒绝原因和 CANNBot 补充样本。
2. 按 Task 1 对所有可用 Basic `combined` Profile 做九 Tool 离线基线回放；每个 Case 人工深审首个、中间（如有）和最后一个 Profile。
3. 在 Checkpoint A 冻结真实问题清单；没有 artifact 证据的问题不要改代码。
4. 按 Task 2–5 只修独立 Analyzer 中已复现的共享、Compute、Dataflow、Schedule 问题，并为每个实际修缮补最小 CPU 测试。
5. 在 Checkpoint B 通过后，将有效核心修缮同步到 `modes/basic_wiki-tool/pto_analyzer`，再处理 Task 7 的 Mode 专属适配。不要用副本差异反向改独立版本。
6. 按 Task 8 对两份 Analyzer 做全样本离线回放；高基数明细只做受控分页检查，摘要必须保留完整事实和来源覆盖。
7. 按 Task 9 完成测试、归档哈希核对和报告。

## 九个 Tool 的检查边界

- Compute：`compute_mapping_check`、`compute_unit_activity`、`compute_task_share` 检查 build/rank/dispatch 身份、PMU 单位和 task/callable 关联；不下 Compute bottleneck 结论。
- Dataflow：`tile_access_check`、`buffer_pressure_check`、`tile_memory_allocation_summary` 检查 Hint、Scope、静态 allocation 的原始字段、来源、单位和分组；不下运行时容量/峰值/收益结论。
- Schedule：`dependency_path_check`、`dispatch_gap_check`、`task_distribution_check` 检查 rank/dispatch/core 边界、时间覆盖、依赖端点和分页；不从数量/周期推断负载均衡或瓶颈。
- `pipeline_overlap_check` 保持停用：现有 Profile 没有可关联的 Compute/MTE runtime 起止区间。

## 必须交付

- 独立 Analyzer 的必要小修缮和 CPU 测试；
- Basic Wiki 复制体的核心同步、必要 Mode 适配和对应测试；
- `reports/stage6_profile_manifest.json`；
- `reports/stage6_tool_matrix.md`；
- 两份 Analyzer 的离线回放摘要和 `stage6_review.md`；
- 报告中的 `ptobench_cli_invoked=false`、`npu_accessed=false`、`hardware_actions_added=0`，以及原始 Profile/artifact index 哈希不变证据。

如果某个 Session 完成但 Profile artifact 缺失、身份不一致、格式不支持或无法关联，请记录为排除/采集限制并继续处理其他 Case；不要填零、猜测、绕过保护或自行发起新的硬件任务。
