# PTOmni 实现启动 Prompt

请按照以下计划开始实现 PTOmni：

计划文档：

`modes/PTOmni/plans/1118/plan.md`

任务清单：

`modes/PTOmni/plans/1118/todo.md`

## 当前代码基线

开始前先阅读：

1. `modes/PTOmni/plans/1118/plan.md`
2. `modes/PTOmni/design_docs/1112/PTOmni_整体架构设计_2026-11-12.md`
3. `modes/PROTOCOL.md`
4. `modes/basic_wiki-tool/runner.py`
5. `modes/basic_wiki-tool/tools.py`
6. `modes/basic_wiki-tool/analyzer_adapter.py`
7. `modes/basic_wiki-tool/bridge/pi_analyzer.ts`
8. `modes/basic_wiki-tool/analyzer_manifest.json`
9. `modes/basic_wiki-tool/tests/test_mode.py`
10. `modes/basic_wiki-tool/tests/test_analyzer_adapter.py`
11. `modes/basic_wiki-tool/tests/test_pi_bridge.py`
12. `modes/ptomni/pto_analyzer/README.md`
13. `modes/ptomni/pto_analyzer/profile.py`
14. `modes/ptomni/pto_analyzer/toolset.py`
15. `modes/ptomni/pto_analyzer/tests/test_toolset.py`
16. `modes/ptomni/pto_analyzer/planning/stage6/README.md`
17. `modes/ptomni/pto_analyzer/planning/stage6/TASK_CHECKLIST.md`

当前 Analyzer 事实：

- `modes/ptomni/pto_analyzer` 是功能源头。
- `modes/basic_wiki-tool/pto_analyzer` 是 Basic Mode 的独立运行时副本，可以做 Mode-local import、Broker/socket、错误和审计适配。
- 两份实现都提供 Compute、Dataflow、Schedule 各三个只读工具，共九个工具。
- 八个工具支持不透明 Cursor 分页；`tile_memory_allocation_summary` 返回聚合摘要。
- `ProfileRef.from_event`、`ProfileArchive` 和 protection manifest 负责 Profile/Event/Candidate/artifact 身份校验。
- Stage 6 已完成真实 held-out 离线回放；不要重复实现 Analyzer，不要恢复 `pipeline_overlap_check`。

当前 Basic transport 事实：

- Tool specs 在 Profile 存在前通过 Pi extension 注册。
- Pi extension 通过 `PTOBENCH_PI_TOOL_SOCKET` 发送 `registered`、`call`、`cancel` 请求。
- ToolServer 串行处理分析，并在 `method/analyzer_calls/<broker_id>/` 保存 request/result。
- `analyzer_registration.json` 只证明 names/active_names 注册和激活，不证明模型实际调用。
- 关闭时未完成请求必须标记 `interrupted`；取消、重复 tool_call_id、断开连接和非 JSON 输出要保留明确终态。
- Basic Adapter 未指定 `profile` 时会选择最新合法 Profile。PTOmni 不使用这个隐式规则；Host 必须把本 Round 的确切 `ProfileRef` 绑定到工具会话。

## 实现目标

实现一个轻量、顺序、可恢复的 PTOmni 动态 Agent Team：

1. 首个优化 Round 固定启用 Compute、Dataflow、Schedule 三个 Tuner。
2. 后续 Round 启用几个、哪些 Tuner 完全由 Lead 决定，Host 不增加人数偏好、不自动增减、不排序重写。
3. Host 在 Tuner 修改前为 Parent 采集一次 combined Profile，并将确切 EventRef 分发给本 Round Tuner。
4. 每个 Tuner 从同一个 Parent fork 独立 workspace，Tuner 按顺序执行。
5. Tuner 只收到 Parent 和自己的 workspace 路径；Host 不主动暴露其他 Tuner workspace。
6. Assembler 可以选择已有 Candidate，也可以在 Host 创建的临时 workspace 中组合 Candidate；两种路径没有默认优先级；组合 Candidate 必须重新 Evaluate。
7. Curator 每个 Round 固定调用一次并维护 Run 级 `CASE_MEMORY.md`。
8. Challenger 只在明确风险、冲突或证据缺口时按需调用。
9. 所有角色可以按需读取绑定 Profile 的原始片段，但不能访问任意路径，且不默认注入整份 Profile。
10. PTOBench Event、预算、correctness 和 clean latency 是唯一事实来源。

## 重要实现边界

- 业务逻辑放在 `modes/ptomni/`。
- 优先复用 `modes/_shared` 和 `basic_wiki-tool` 已验证的 Pi 生命周期、Wiki 资源冻结、ToolServer、bridge、取消和归档逻辑。
- 不复制 `modes/basic_wiki-tool/pto_analyzer` 到 PTOmni；直接导入 `modes/ptomni/pto_analyzer`。
- 默认不修改 `evaluator/`、Launcher 或公共 Pi 接口。只有 Task 2 的真实测试证明隔离运行时缺文件时，才做最小公共兼容修改，并保留失败证据和回归测试。
- 不建立消息总线、数据库、向量库、常驻 Agent 服务、复杂工作流引擎、第二套硬件账本或并行 Tuner。
- 不让 Analyzer 采集 Profile、调用 PTOBench、写 Candidate 或判断 bottleneck。
- 不恢复 `pipeline_overlap_check`，不增加新的 Analyzer 工具、Profile diff API 或自动 Profile 选择器。

## 执行规则

1. 从 Task 1 开始，按 `plan.md` 的依赖顺序推进。
2. 每次只实现一个完整任务；完成后运行该任务的 focused tests。
3. 每次修改前先说明文件范围；不要覆盖工作区已有修改。
4. 每个角色结果必须保存结构化 handoff，同时保留原始 Prompt、stdout/stderr、Pi session 和工具调用记录。
5. Analyzer transport 必须实现或复用 `registered/call/cancel`、serial execution、tool_call_id 去重、取消、断开和中断收尾。
6. 每个 Analyzer 调用结果都要记录 `profile.event_id`、`candidate_sha256`、tool name、arguments、tool_call_id、terminal status、source coverage 和 limitations。
7. `ProfileRef` 必须由 Host 从该 Round 的已完成 combined Profile Event 创建；不得用“当前最新 Profile”替代 Round 绑定。
8. Curator 失败时只重试记忆整理，不重放 Profile/Evaluate；Round 在记忆成功写入前不能关闭。
9. 完成一个任务后更新 `todo.md`，只勾选确实完成且验证通过的任务。
10. 不要因为计划中有公共运行时缺口就预先修改公共代码；先完成 Mode-local 验证。

## 第一项任务

现在从 Task 1：冻结 PTOmni 领域契约与 CPU fixture 开始。完成后报告：

- 修改了哪些文件；
- 契约字段和身份校验规则；
- 运行了哪些 focused tests；
- 测试结果；
- 仍然存在的风险或需要后续确认的接口。
