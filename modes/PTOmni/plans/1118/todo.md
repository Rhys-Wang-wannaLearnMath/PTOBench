# PTOmni 实现任务清单（2026-11-21 修订）

以下清单对应 plan.md 的任务编号，按依赖顺序执行。每项完成前必须满足 plan.md 中的验收标准和验证步骤。

## 阶段 0：契约与运行时基础

- [x] Task 1：冻结 PTOmni 领域契约与 CPU fixture
- [x] Task 2：验证 Mode-local 运行时边界，只有被真实失败证明必要时才修改公共隔离运行时
- [x] Task 3：创建 PTOmni 方法入口骨架
- [x] Task 4：实现 Run Records、Round Archive 与原子恢复

## Checkpoint A：协议与基础

- [ ] Task 1–4 的 focused tests 通过
- [ ] fake 契约、记录恢复和隔离运行时导入通过
- [ ] 空 Round 可以创建、推进和恢复

## 阶段 1：Host、Runner 与角色会话

- [x] Task 5：实现 PTOBench RunnerAdapter
- [x] Task 6：实现短时 Role Session Adapter 与 Analyzer transport
- [x] Task 7：实现 Host 单 Round 骨架
- [x] Task 8：接入 fork、Candidate 身份和 Tuner/Assembler workspace 视图
- [x] Task 9：实现首轮固定团队与后续 Lead 动态选择

## Checkpoint B：无 Guidance 的完整 Team 闭环

- [x] Task 5–9 的 focused tests 通过
- [x] 首轮三 Tuner 和后续任意合法组合均可在 fake Runner 完成
- [x] fork、dossier、Assembler 组合 workspace 和恢复记录通过

## 阶段 2：角色交付与辅助角色

- [x] Task 10：实现 Tuner handoff、Evaluate 记录和策略违规记录
- [x] Task 11：实现 Assembler 直接选择与组合候选
- [x] Task 12：实现 Curator 长期记忆和 Challenger 触发

## 阶段 3：接入现有 Wiki、Analyzer 和 Profile 读取

- [x] Task 13：接入冻结 Wiki 与有界 WikiReader
- [x] Task 14：接入现有 PTOAnalyzer ToolSession、Basic bridge 契约和注册/取消/中断审计
- [x] Task 15：实现绑定 Event 的原始 Profile Reader

## Checkpoint C：Guidance 完整接入

- [x] Wiki snapshot、Analyzer ToolSession、原始 Profile Reader 的 CPU tests 通过
- [x] Tuner 使用共享 Parent combined Profile
- [x] Assembler 额外诊断只绑定组合 Candidate
- [x] Guidance 读取不产生额外硬件动作

## 阶段 4：收尾、归档与验证

- [x] Task 16：完成 prepare/run/collect 和会话归档
- [x] Task 17：补齐 CPU 集成测试与回放
- [ ] Task 18：受控真实 PTOBench CLI 验收
- [ ] Task 19：完成实现审计和文档同步

## Checkpoint D：可投入使用的首版

- [ ] 所有 PTOmni CPU tests 通过
- [ ] 相关 PTOBench method/isolation tests 通过
- [ ] 至少一个受控真实 Session 通过
- [ ] Run 可由 PTOBench Event、Round Archive 和 CASE_MEMORY.md 重建
- [ ] 没有残留 socket、未声明 archive、重复硬件动作或无法解释的 Candidate 选择

## 每个任务的通用完成条件

- [ ] 任务验收标准全部满足
- [ ] 任务指定的 focused verification 已执行并记录结果
- [ ] 不扩大到任务未声明的公共代码或新服务
- [ ] 失败、不可用和中断状态有明确记录
- [ ] 代码/测试通过 git diff --check
