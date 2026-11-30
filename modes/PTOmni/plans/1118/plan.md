# PTOmni 实现计划（2026-11-21 修订）

## 1. 目标与范围

本计划把 2026-11-12 版 PTOmni 架构落成一个可以在 PTOBench 方法协议中运行的、顺序推进的轻量动态 Agent Team。目标是先得到一个可恢复、可审计的 Host 闭环，再把已经整理好的 Wiki 和已经完成的 PTOAnalyzer 接入同一条闭环。本修订结合 2026-11-21 的 PTOBench、`basic_wiki-tool` 和两份 PTOAnalyzer 实现，明确复用边界和实际工具传输契约。

实现后的主流程是：

1. PTOBench Launcher 创建一个 Session，并把方法交给 modes/ptomni/runner.py。
2. Host 读取当前 Parent Candidate 和 Run 状态，调用 Lead 生成并校验 RoundPlan。
3. 首个优化 Round 固定启用 Compute、Dataflow、Schedule 三个 Tuner。之后每个 Round 启用几个、哪些 Tuner，完全由 Lead 决定；Host 不增加人数偏好、评分或自动改写。
4. Host 在 Tuner 改代码前，对 Parent 采集一次新的 combined Profile，并把同一个 Profile Event 按专长交给入选 Tuner。
5. 入选 Tuner 按顺序从同一个 Parent fork 独立 workspace，修改自己的 Candidate，并在计划授权范围内请求 Evaluate。
6. Assembler 只读查看所有入选 Tuner 的候选、diff、解释、Profile/Analyzer 观测和 Evaluate 结果；它可以选择已有 Candidate，也可以在有依据且获授权时在临时 workspace 中组合改动。每个新组合都必须重新 Evaluate。
7. Host 只把通过验证的 Assembler 决定写入 current_candidate；PTOBench Events 仍是 correctness、clean latency、Profile 和硬件动作的权威事实。
8. Curator 在每个 Round 结束时调用一次，维护本次 Run 生命周期内唯一的 CASE_MEMORY.md。Challenger 只在有明确风险、冲突或证据缺口时按需调用。
9. collect 阶段归档 RunState、Round 记录、角色会话、Wiki manifest、Analyzer 调用和长期记忆。

本计划只描述实现，不修改当前架构决策。它不重写 PTOAnalyzer，不重新抓取 Wiki，不建 Agent 消息总线、数据库、向量索引、常驻角色服务或通用工作流引擎。

## 2. 代码基线

### 2.1 PTOBench 方法协议

方法必须提供：

    python modes/ptomni/runner.py preflight request.json
    python modes/ptomni/runner.py prepare request.json
    python modes/ptomni/runner.py run request.json
    python modes/ptomni/runner.py collect request.json

Launcher 已经按 mode.yaml 动态加载方法，不需要为 PTOmni 增加方法名分支。方法负责角色编排、Prompt、Wiki/Analyzer 接线和自己的记录；PTOBench 负责 Case、Workspace、Profile、Evaluate、硬件预算、Event 和最终结果。

### 2.2 当前可直接复用的 PTOBench 接口

- evaluator.agent_cli.py 提供 evaluate、profile、fork 三个受管 Agent CLI。
- fork 是零硬件动作的 Session 操作，返回新的注册 workspace，并保存 parent 关系。
- combined profile 是一次硬件动作；它只生成诊断产物，不提供 correctness 或 clean latency。
- evaluate 是 correctness 和 clean latency 的权威操作，一次接受的动作消耗一次硬件预算。
- workspace.fork_workspace、workspace.validate_workspace、workspace.source_manifest 和 Session Event 读取可用于 Host 的 Candidate 身份管理。
- basic_wiki-tool 已有 Pi preflight/prepare/run/collect、Wiki 冻结、只读资源、Analyzer Adapter、Unix socket ToolServer、Pi bridge、注册握手、调用记录、取消/中断清理和归档流程，可作为 PTOmni 的工程接线参考。
- `basic_wiki-tool` 的 Analyzer 传输协议是：静态 specs 在 Profile 存在前注册；Agent 通过 `PTOBENCH_PI_TOOL_SOCKET` 调用；Broker 通过 `registered/call/cancel` 三类消息工作；每次调用在 `method/analyzer_calls/<broker_id>/` 保存 request/result；`analyzer_registration.json` 只证明工具注册和激活，不证明模型实际调用。
- Basic Adapter 在未指定 `profile` 时会选择当前 Session 最新的合法 completed combined Profile；PTOmni 不直接复用这个隐式选择规则。PTOmni Host 必须先为本 Round 采集并冻结确切 EventRef，再把该身份注入角色工具上下文；旧 Profile 或其他 Candidate 只能通过显式授权读取。

### 2.3 已完成的 PTOAnalyzer

现有目录 modes/ptomni/pto_analyzer 提供：

- ProfileRef.from_event(session_root, event_seq)
- ProfileArchive 的受保护 Profile 读取
- open_toolset(tuner, profile_ref)
- ToolSession.tool_specs、initial_summary、call
- Compute、Dataflow、Schedule 各三个只读工具，共九个工具
- Candidate digest、Event、artifact index、protection manifest 和原始 artifact hash 校验

PTOAnalyzer 不采集 Profile、不调用 PTOBench、不改 Candidate、不接受任意文件路径，也不推导自动根因结论。Stage 6 已完成独立版本和 Basic 复制体的真实 held-out 回放：九个工具的核心结果、权限和限制语义一致；真实修缮包括 `dispatch_gap_check` 在同一 ToolSession 分页时缓存 merged trace 计数，以及 Profile protection root 使用 `event_seq` 而不是 `attempt_id`。这些修缮已经在两份实现和对应 CPU/Adapter 测试中体现。

两份代码的关系是：

- `modes/ptomni/pto_analyzer` 是功能源头，Host 应优先依赖它。
- `modes/basic_wiki-tool/pto_analyzer` 是 Basic Mode 的独立运行时副本。它可以为 Mode-local import、Profile Broker、socket/bridge、错误包装和调用审计做适配。
- 接入验收比较九个工具名、角色权限、核心 observations、source coverage、limitations 和 Profile identity；不再要求两份 Python 文件字节级一致。
- PTOmni 不复制 Basic 的 `pto_analyzer` 目录，也不把 Basic 的自动 Profile 选择器当成公共 API。

### 2.4 Wiki

当前设计基线使用 pto_wiki/pypto_wiki。它已有 INDEX.md、主题目录、README 和整理后的来源内容。PTOmni 需要做的是在 prepare 阶段冻结只读快照，在运行时做有界的本地关键词/索引读取，并记录实际暴露的来源；不引入在线搜索或向量数据库。

### 2.5 公共运行时边界

Stage 5 的 `basic_wiki-tool` 已证明：PTOAnalyzer 可以作为 Mode-local 运行时代码和 Host-side Broker 接入，不需要修改 PTOBench 公共隔离层、Runner 或公共 Pi 接口。PTOmni 首选沿用这个边界。当前隔离运行时缺口只有在真实 PTOmni 接入测试中被证明后才处理：

- 默认不修改公共 `evaluator/common.py`、`evaluator/isolation.py`、Launcher 或公共 Pi 接口。
- 若实际测试证明方法加载或保护确实缺文件，才登记/保护真实必要的 Mode 文件和子包，并补对应隔离测试。
- 不得把 PTOmni Host、角色、Round、Wiki 或 Analyzer 业务逻辑塞进公共层。

除上述运行时收集/保护改动外，Host、角色、Round、Wiki、Analyzer Adapter 和权限策略全部放在 modes/ptomni/ 内。不要把 PTOmni 业务逻辑塞进 evaluator 或 Launcher。

## 3. 轻量实现架构

### 3.1 一个 Host，顺序执行

runner.py 只负责协议入口和错误边界。host.py 负责一次 Run 的顺序流程，内部用普通函数划分：

    prepare_run
    run_until_stop
    run_round
    close_round

不实现独立服务、消息总线、通用状态机或并行 Tuner。每个角色是短时 Pi 会话；Host 在角色结束后读取其结构化结果，写入 Round 文件，再启动下一个角色。

### 3.2 Host 内部模块

建议的最小代码布局如下：

    modes/ptomni/
      mode.yaml
      runner.py
      host.py
      contracts.py
      records.py
      runner_adapter.py
      role_session.py
      prompts.py
      wiki_reader.py
      analyzer_adapter.py
      profile_reader.py
      tool_server.py              # 优先薄复用 basic_wiki-tool/tools.py 的协议
      bridge/pi_analyzer.ts       # 复用已验证的 Pi bridge 结构
      analyzer_manifest.json      # Host 可见工具 specs/路由的冻结身份
      tests/
        conftest.py
        test_contracts.py
        test_records.py
        test_runner_adapter.py
        test_host_round.py
        test_role_session.py
        test_wiki_reader.py
        test_analyzer_adapter.py
        test_profile_reader.py
        test_integration_fake.py

优先复用 modes/_shared 的 backend/config/provider/recording 和 basic_wiki-tool 中已经验证的 transport/资源逻辑。只有现有模块的导入边界不适合运行时复制时，才在 modes/ptomni 下保留必要的薄副本；不要复制 PTOAnalyzer 的实现。

### 3.3 核心接口

Host 使用以下稳定接口，具体实现可保持普通 Python 类：

    RunnerAdapter.fork(parent_workspace, owner, round_id) -> WorkspaceRef
    RunnerAdapter.profile(workspace, authorization) -> EventRef
    RunnerAdapter.evaluate(workspace, authorization) -> EventRef
    RunnerAdapter.read_events() -> list[EventRef]

    RoleSession.invoke(role, task_context, workspace=None, tool_scope=...) -> RoleOutput

    WikiReader.search(query, case_context, limit) -> list[KnowledgeHit]
    AnalyzerAdapter.open(role, profile_event) -> ToolSession
    ToolServer.registered/call/cancel -> audited transport result
    ToolServer.registered/call/cancel -> audited transport result
    ProfileReader.read(profile_event, artifact_selector, limit) -> ProfilePage

    Records.write_round_plan(...)
    Records.write_experiment(...)
    Records.write_assembler_decision(...)
    Records.append_case_memory(...)

每个接口都必须带身份、权限、来源和不可用语义；调用方不接触 PTOBench 受保护路径、Profile 原始归档路径或 Analyzer 内部解析格式。

## 4. 数据契约与目录布局

### 4.1 RoundPlan

Lead 的输出经过 Host 严格校验后才会冻结。最小字段：

    schema_version
    run_id
    round_id
    parent_candidate_ref
    problem_statement
    success_criteria
    selected_tuners: [Compute | Dataflow | Schedule]
    tuner_tasks: {role: task, primary_mechanism, secondary_mechanisms}
    allowed_actions:
      tuner_evaluate
      assembler_evaluate
      assembler_profile
      assembler_analyzer_roles
    profile_policy: {required: true, mode: combined, parent: true}
    challenger_trigger
    stop_conditions

首个优化 Round 的 selected_tuners 必须正好包含三个专长各一次。后续 Round 接受 Lead 给出的任意非空有效组合；不添加默认人数、不排序、不扩充，也不在提示中暗示多选或少选。

Host 校验：

- Round 编号、Parent Candidate、Case 和 Session 必须匹配当前 Run。
- 角色名称、机制标签和动作权限必须在白名单内。
- Profile policy 只能使用当前 PTOBench 支持且 Analyzer 能识别的 combined Profile。
- 预算上限不能超过 PTOBench Session 公开预算；Lead 不能直接设置事实账本或剩余动作数。
- Assembler 额外 Profile/Analyzer 只能绑定待诊断 Candidate，并且必须有明确授权。

### 4.2 ExperimentResult

每个 Tuner 和 Assembler 都返回同一类可审计结果，至少包含：

    role
    round_id
    workspace_ref
    candidate_ref
    hypothesis
    changes
    rationale
    observed_evidence
    profile_refs
    analyzer_refs
    evaluate_refs
    limitations
    status: pass | fail | incomplete | rejected

Candidate digest、Event 序号、latency、correctness、剩余预算等事实由 Host 从 PTOBench 返回值和 Event 读取填入；Agent 只能提供解释、假设和变化说明。

### 4.3 AssemblerDecision

Assembler 的结果必须说明：

    selected_candidate_ref
    selected_workspace_ref
    source_candidates
    composition_attempted
    composition_workspace_ref
    composition_evaluate_ref
    decision_reason
    evidence_refs
    next_parent_candidate_ref
    status

Assembler 可以选择已有 Candidate，也可以组合后提出新 Candidate；Host 不预设倾向。若组合 Candidate 未经 Evaluate 通过，不得成为下一轮 Parent。

### 4.4 RunState 与状态阶段

RunState 只保存继续流程所需的最小状态：

    case_ref
    current_candidate
    best_candidate
    round
    round_status: idle | planning | executing | assembling | verifying | curating | closed
    stop_status: continue | stop | budget_exhausted | blocked

PTOBench 仍保存硬件预算和正式 Event；RunState 不复制动作计数。Curator 失败时 Round 停在 curating，恢复只重试记忆写入，不重放硬件动作。

### 4.5 方法记录目录

建议在 Session 的 method/ptomni/ 下保存：

    run_state.json
    config.json
    CASE_MEMORY.md
    rounds/
      round_000/
        round_plan.json
        parent.json
        shared_profile.json
        tuner_compute/
          handoff.json
          experiment.json
          candidate_manifest.json
          evaluate_refs.json
          agent_session/
        tuner_dataflow/
        tuner_schedule/
        assembler/
          inputs_manifest.json
          decision.json
          composition.json
        challenger/
          review.json
        curator/
          update.json
      round_001/
    wiki_manifest.json
    analyzer_manifest.json
    profile_reads.jsonl
    policy_violations.jsonl

大文件和原始 Agent 会话只归档一次，并通过相对引用连接。Round 文件保存结构化摘要和 EventRef，不复制 PTOBench 原始结果。

## 5. Round 运行时设计

### 5.1 完整顺序

Host 对每个 Round 按以下顺序执行：

1. 读取并校验当前 RunState、Parent workspace 和最近的 Case Memory 摘要。
2. 调用 Lead，获得 RoundPlan；首轮由 Host 校验固定三 Tuner，后续完全接受 Lead 的有效选择。
3. 将 RoundPlan 写入 round_plan.json 并冻结，状态变为 executing。
4. 在任何 Tuner 改代码前，对 Parent workspace 执行一次 combined Profile。成功后生成唯一 shared_profile EventRef；失败或预算不足则记录不可用状态，不静默复用旧 Profile，也不启动本轮 Tuner 修改。
5. 为每个入选 Tuner 从同一个 Parent fork 一个 workspace。fork 每个 Tuner 只做一次，后续在该 workspace 内完成多次编辑和授权 Evaluate。
6. 顺序调用 Tuner。每个 Tuner 只收到 Parent workspace、本身 workspace、RoundPlan、shared_profile 引用、专长 Analyzer 和相关 Wiki 片段；Host 不主动给出同轮其他 Tuner workspace 路径。
7. 收集每个 Tuner 的结果、diff、Candidate manifest、Analyzer 调用和 Evaluate Event。
8. 为 Assembler 生成只读输入 dossier，包含所有 Tuner 的代码快照/diff、解释、原始结果引用和结构化事实。需要组合时由 Host 从明确 Parent 创建一个临时 Assembler workspace。
9. 顺序调用 Assembler。若它选择已有 Candidate，Host 检查该 Candidate 有通过的 Evaluate；若它产出组合 Candidate，Host 执行并检查新的 Evaluate。
10. 必要时按 Lead 授权执行 Assembler 的组合 Profile 和相关 Analyzer；不重复采集 Parent 基线。
11. 更新 current_candidate；best_candidate 由已验证且可比的 PTOBench 结果确定性维护，不由 Agent 直接设置。
12. 若存在具体风险、冲突或证据缺口且满足 RoundPlan trigger，调用 Challenger；否则不调用。
13. 固定调用 Curator 一次。它读取本轮记录，返回带来源的记忆更新；Host 原子更新 CASE_MEMORY.md。
14. 将状态改为 closed，保存停止原因和下一轮 Parent；若 Curator 失败则停留在 curating。

### 5.2 首轮与后续 Round

- 首轮固定三个 Tuner 是唯一的人数规则。
- 后续 Lead 可以选择任意有效数量和组合；Host 不自动补齐、删减、排序或提示人数偏好。
- 没有有效 Tuner 的计划直接结束或拒绝，不创建空转 Round。
- Tuner 串行执行，硬件动作也串行执行。未来若 PTOBench 明确支持设备租约和并发，再单独设计并发，不在首版实现。

### 5.3 下一轮可见性

下一轮的角色可以按需查看上一轮目录和 CASE_MEMORY.md。Host 不把全部历史自动塞进 Prompt；Lead 获得当前状态和有限摘要，Tuner 获得任务相关的 Parent、历史引用和自己需要的资料，Assembler 获得当前 Round 的全部 Tuner 结果。历史目录保留，不做强行隔离，以便复查和知识积累。

## 6. Workspace、Candidate 与权限

### 6.1 Workspace 生命周期

- 初始 PTOBench workspace 是 Run 的 worker_000，作为首个 Parent。
- 每个 Tuner 从同一个 Parent 调用一次 ptobench fork，得到 worker_NNN。
- Assembler 只在要编辑或组合时由 Host 调用 fork，得到临时 workspace；选择已有 Candidate 时不额外 fork。
- Lead、Curator、Challenger、Wiki Reader、Analyzer 不需要代码 workspace。
- Host 在记录里保存 workspace id、parent id、fork Event、Candidate source manifest 和当前 owner。

### 6.2 Tuner 的可见性

Host 只把 Parent 和本 Tuner workspace 传给 Tuner，不主动传其他 Tuner 路径。每个 Tuner 只写自己的 Candidate；不共享可写 Candidate。

PTOBench 当前 Agent 沙箱把同一 Session 的 workspaces 作为一个工作区根挂载，且公共 CLI Broker 不提供基于角色的完整文件系统隔离。因此首版只承诺“路径不主动暴露、输入 dossier 最小化、记录和 Host 流程隔离”，不宣称强安全隔离。若 Agent 主动搜索并读到其他目录，Host 记录为可观察事实，不修改 PTOBench 做一套新的容器系统。

### 6.3 Assembler 的视图

Host 为 Assembler 生成只读 dossier：

- 每个 Tuner 的 Candidate source manifest、diff 和说明。
- 与 Candidate 绑定的 Profile/Event/Analyzer/Evaluate 引用。
- 必要的代码快照，按源文件哈希核对。
- 本轮工作记录和失败信息。

Assembler 看到的是所有入选 Tuner 的完整工作结果，但 dossier 目录本身只读。它要组合时，Host 创建独立临时 workspace；Assembler 在那里编辑，不直接写 Tuner workspace。组合 Candidate 的 source manifest 和 Evaluate 必须重新记录。

### 6.4 CLI 权限现实

PTOBench 公共 Agent CLI 目前按 Session 和 workspace 授权，不识别 PTOmni 角色。首版由 Host 的 RoundPlan、角色 Prompt、受管 Role Session、动作前后 Event 检查和 policy_violations.jsonl 实现轻量权限策略：

- Host 固定执行每轮 Parent Profile，Tuner 不需要自行 Profile。
- Tuner 只在计划允许时使用 Evaluate；Assembler 的 Profile/Analyzer 只能使用授权 Candidate。
- 角色直接请求未授权 CLI 时，Host 在收集阶段标记违规并停止后续动作；不尝试回滚已经消耗的 PTOBench 动作。

这保留当前公共代码的简单性，也明确不把 Prompt 当作强安全边界。若以后需要硬拒绝某种角色动作，应优先在 PTOBench Broker 增加显式 action policy，而不是在 PTOmni 中复制一个评测系统；该增强不属于本期计划。

## 7. 角色与交接

### 7.1 Role Session Adapter

Role Session Adapter 复用 Pi profile、provider、isolation.agent_command、agent_launch 和 `basic_wiki-tool` 已验证的 ToolServer/bridge 传输模式，每次只启动一个短时 Agent。顺序会话共享 PTOBench Session，但不共享 Agent 对话。

每次调用：

1. Host 写入角色专属 prompt 和只读上下文。
2. Host 为 Tuner/Assembler 绑定 workspace，为 Lead/Curator/Challenger 不绑定代码 workspace。
3. Host 绑定可用工具：Tuner 专长 Analyzer、Assembler 获批的组合 Analyzer、原始 Profile 只读读取和 Wiki 读取。静态 specs 可以在 Profile 存在前注册，实际 ToolSession 必须绑定 Host 选定的 ProfileRef。
4. Pi 会话结束后读取结构化 handoff，归档 native session、Prompt、registered 握手、工具调用和 stderr/stdout；调用终态沿用 `success/error/cancelled/interrupted`。
5. 结构不合法时最多进行一次同角色修正调用；仍失败则记录 incomplete，不重放硬件动作。

首版不追求多 Agent 并发。Pi 原生 session 目录按角色顺序归档到各自 Round 目录，避免不同角色的会话文件互相覆盖。

### 7.2 Lead

Lead 不写 Candidate、不调用 PTOBench CLI、不调用 PTOAnalyzer。它只接收当前状态、最近结果、Case Memory 短摘要、适用 Wiki 片段和预算公开信息，输出 RoundPlan。Host 负责所有权限和身份校验。

### 7.3 Tuner

Tuner 只负责自身机制方向的假设、修改、解释和实验。它收到 Parent、本身 fork workspace、shared Profile Event、专长 Analyzer、相关 Wiki 和历史引用；它看不到其他 Tuner 的主动交接。

Tuner handoff 必须包含：

- 做了什么修改，以及修改涉及的文件。
- 为什么这样修改，假设是什么。
- 观察到哪些 Profile/Analyzer 事实，哪些只是推断。
- 调用了哪些 Evaluate，结果和失败原因是什么。
- 仍然不确定什么，建议后续检查什么。

### 7.4 Assembler

Assembler 与 Tuner 的区别是视角和责任：Tuner 纵向探索一个机制；Assembler 横向比较所有方案、检查兼容性，并决定直接交付已有 Candidate 还是综合 Candidate。两种路径都必须按证据决定，没有默认倾向。

Assembler 具有经 Host 授权的 Evaluate 和 Profile 能力。它可以对组合 Candidate 运行 Evaluate；只有组合结果确实需要额外诊断、绑定准确 Candidate 且预算允许时，才运行 Profile 并获得相关 Analyzer。Assembler 不默认获得所有专长 Tool。

### 7.5 Curator

Curator 每个 Round 固定调用一次，包括实验失败、Profile 不可用或预算耗尽的 Round。它不写 Candidate、不调用 PTOBench、不直接修改记忆文件，只返回结构化记忆更新。Host 校验引用并原子追加/更新 CASE_MEMORY.md。

记忆条目至少记录：Round 问题、Lead 计划、每个 Tuner 的分析和修改、Evaluate/Profile 结果、Assembler 决定、失败和未知、可复用经验、下一轮线索以及对应来源引用。它保留历史事实，不把 Agent 的推测写成结论。

### 7.6 Challenger

Challenger 只有在 Lead 设定 trigger 或 Host 发现已声明的冲突/证据缺口时调用。它只读审查具体主张，返回最强反例、替代解释、缺失证据和一个区分性检查建议；没有 workspace、Profile、Evaluate 或否决权。

## 8. Wiki、PTOAnalyzer 与 Profile

### 8.1 Wiki

prepare 阶段：

- 检查 pto_wiki/pypto_wiki 的 regular file/directory、INDEX.md 和哈希。
- 复制到 method/resources/pypto_wiki，并保存 manifest、版本/内容摘要。
- 为需要 Wiki 的 workspace 生成只读可见目录或有界片段。

运行阶段：

- WikiReader 先使用 INDEX.md 和 Case/module/entry/设备版本做关键词过滤。
- 返回少量页面片段、来源路径、适用范围和 snapshot hash。
- 记录每次 Agent 实际看到的 source refs；无匹配时返回明确的 no-match，不伪造知识。

### 8.2 Parent Profile 与 Analyzer

每个优化 Round 必须先对 Parent 执行一次 combined Profile。Host 从返回 event_seq 创建 `ProfileRef`，再用 `ProfileArchive` 验证其 Event、Candidate digest、artifact index、protection manifest 和原始 artifact hash，并保存：

    profile_event_id
    event_seq
    workspace_ref
    candidate_sha256
    action_status

入选 Tuner 通过 AnalyzerAdapter.open(role, shared_profile_event) 获得自己的 ToolSession。每个 Tuner 只能看到 Compute、Dataflow 或 Schedule 对应的三个工具；工具调用结果记录 profile identity、source coverage、limitations、调用参数和 Broker 终态。Analyzer 只读、离线，不产生硬件动作。

九个工具中，八个支持不透明 Cursor 分页，`tile_memory_allocation_summary` 返回聚合摘要。Cursor 绑定 tool、tuner、event_id、candidate_sha256 和版本，只能在同一 ToolSession 中续读，不能选择其他 Profile。

PTOmni 的 Pi 接线复用 Basic 的五个约定：静态 specs 注册、`registered` 握手校验 names/active_names、`call` 串行执行、Abort 发 `cancel`、关闭时由 collect 把无终态请求标记为 `interrupted`。`analyzer_registration.json` 只作为可见性审计，不当作模型使用证据。

Assembler 的额外诊断只接受显式的组合 Candidate Profile Event；不能把 Parent Profile 的分析结果伪装成组合 Candidate 的证据。Assembler 可按需使用一个或多个实际涉及机制的专长 Tool，但 Host 不自动开放全部九个工具。

### 8.3 原始 Profile 只读查看

所有角色可以按需请求与任务相关的原始 Profile 内容，但 Host 必须：

- 要求明确 EventRef，不接受任意路径。
- 通过 ProfileArchive 校验 Event、Candidate、artifact index、protection manifest 和文件哈希。
- 只返回允许的 artifact selector、分页文本/结构化片段和来源引用。
- 不主动把整份 Profile 放进角色上下文，不提供原始归档根目录。
- 将读取记录写入 profile_reads.jsonl。

该能力和 PTOAnalyzer 是两条路径：Analyzer 返回结构化观测，ProfileReader 返回经身份校验的原始内容。

## 9. 分阶段任务

下面的任务按依赖顺序排列。每个任务应在一次聚焦实现会话内完成，任务不承担与标题无关的重构。

### 阶段 0：契约与运行时基础

#### Task 1：冻结 PTOmni 领域契约与 fixture

**描述：** 在 modes/ptomni/contracts.py 中定义 RoundPlan、WorkspaceRef、EventRef、ExperimentResult、AssemblerDecision、RoleOutput、RunState 的最小结构和校验；准备 CPU-only 的 fake Event/Workspace fixture，使后续 Host 测试不需要 NPU。

**验收标准：**

- 首轮三 Tuner、后续任意有效 Tuner 组合和动作授权都能被准确表示。
- 缺少身份、错误 Case、非法角色、越权动作、错误 Candidate/Event 关联会被拒绝。
- 合法契约可以稳定 JSON 化和反序列化，未知字段处理策略固定。

**验证：** 运行 modes/ptomni/tests/test_contracts.py；用一组首轮、单 Tuner、多 Tuner、空选、非法选例验证错误码和消息；执行 git diff --check。

**依赖：** 无。

**可能文件：** modes/ptomni/contracts.py、modes/ptomni/tests/test_contracts.py、modes/ptomni/tests/fixtures/contracts.json。

**规模：** M（3 个主要文件）。

#### Task 2：验证 Mode-local 运行时边界

**描述：** 用当前 `basic_wiki-tool` 的成功接入方式验证 PTOmni Host、`modes/ptomni/pto_analyzer` 和 ToolServer 是否能在现有方法生命周期中加载。默认不修改公共 PTOBench；只有测试证明方法或隔离运行确实缺少必要文件时，才提交单独的最小公共兼容改动。

**验收标准：**

- `ptomni` 可以按现有四步协议加载，Host 可以导入独立 PTOAnalyzer，Pi ToolServer 可以读取同一 Session 的 Profile。
- 不修改公共代码即可通过时，形成“无需公共改动”的测试证据。
- 如果确有缺口，变更只覆盖必要 Mode 文件/子包，并证明不会影响 basic、basic_wiki-tool、cannbot。

**验证：** 运行 PTOmni Mode 协议测试、`basic_wiki-tool` 的 method/adapter/bridge 测试和相关 isolation 测试；在无真实 Agent/NPU 环境验证 Host-side import、socket transport 和 fixture Profile。只有出现真实失败时才运行公共 runtime copy 修改后的回归。

**依赖：** Task 1 的包边界定义。

**可能文件：** modes/ptomni/runner.py、modes/ptomni/role_session.py、modes/ptomni/analyzer_adapter.py、modes/ptomni/tests/test_runtime_boundary.py；仅在有失败证据时涉及 evaluator/common.py、evaluator/isolation.py 或对应测试。

**规模：** S–M（默认 4 个 Mode 文件；公共代码仅条件性触及）。

#### Task 3：创建 PTOmni 方法入口骨架

**描述：** 创建 mode.yaml、runner.py、最小 prepare/preflight/collect 和可退出的 run 骨架，遵守方法协议 stdout JSON、错误码、60 秒元数据操作和 Session 上下文约束。此阶段不启动实际 Agent。

**验收标准：**

- mode.yaml 的 id 为 ptomni、implemented 为 true、profile_strategy 为 combined，且入口被 Launcher 接受。
- preflight 不执行硬件动作，只校验 Pi backend、配置和方法资源。
- prepare/collect 的 records/archives 不覆盖 PTOBench 保护文件，run 能以明确的空状态退出。

**验证：** 运行 launcher 的方法加载测试和 modes/ptomni/tests/test_runner_protocol.py；用 fake request 逐个调用四个操作，确认 stdout 只有合法 JSON；检查失败时不暴露凭据。

**依赖：** Task 2。

**可能文件：** modes/ptomni/mode.yaml、modes/ptomni/runner.py、modes/ptomni/tests/test_runner_protocol.py、modes/ptomni/prompts.py。

**规模：** M（4 个主要文件）。

#### Task 4：实现 Run Records、Round Archive 与原子恢复

**描述：** 实现 records.py，把 RunState、RoundPlan、ExperimentResult、AssemblerDecision、Curator 更新和 EventRef 写入 method/ptomni；实现阶段推进、原子写入、历史保留和从已提交 PTOBench Event 恢复。不要实现通用 Event-sourcing。

**验收标准：**

- Round 阶段只能按 planning→executing→assembling→verifying→curating→closed 推进。
- 已关闭 Round 和旧 CASE_MEMORY 条目不会被覆盖；Curator 失败只保留 curating 状态。
- 从硬件动作中断恢复时能识别已提交 Event，重试 Curator 不会重放 Profile/Evaluate。

**验证：** 运行 test_records.py 的正常推进、重复写、崩溃恢复、原子临时文件、损坏 JSON 和记忆失败场景；检查所有引用都能指向真实 Round/Event。

**依赖：** Task 1、Task 3。

**可能文件：** modes/ptomni/records.py、modes/ptomni/tests/test_records.py、modes/ptomni/tests/fixtures/round_archive.json。

**规模：** M（3 个主要文件）。

#### Checkpoint A：协议与基础

- [ ] Task 1–4 完成。
- [ ] fake 契约、记录恢复和隔离运行时导入测试通过。
- [ ] 不需要真实模型或 NPU 就能创建/恢复一个空 Round。

### 阶段 1：Host、Runner 与角色会话

#### Task 5：实现 PTOBench RunnerAdapter

**描述：** 在 modes/ptomni/runner_adapter.py 中封装同一 Session 的 fork/profile/evaluate CLI 调用，解析 ActionResult，读取 Event 和 Candidate source manifest，并把 PTOBench 错误映射为结构化 EventRef。Host 不直接拼接命令或读取内部 staging 路径。

**验收标准：**

- fork、combined profile、evaluate 都只通过公共 CLI；调用前检查 workspace 注册、Case、RoundPlan 权限和本地剩余预算视图。
- 成功、失败、拒绝、中断都保留 event_seq、status、workspace、candidate digest 和 remaining budget 信息。
- Runner 不自行计算 latency、correctness 或硬件动作计数。

**验证：** 用 fake ptobench executable 覆盖 JSON、非零退出、损坏输出、重复调用；用现有 Session test support 验证一次真实 fork/profile/evaluate 的接口契约（硬件测试只在受控环境执行）。

**依赖：** Task 1、Task 4。

**可能文件：** modes/ptomni/runner_adapter.py、modes/ptomni/tests/test_runner_adapter.py、modes/ptomni/tests/fixtures/ptobench_results.json。

**规模：** M（3 个主要文件）。

#### Task 6：实现短时 Role Session Adapter 与 Analyzer transport

**描述：** 复用 modes/_shared 的 profile/provider/recording、isolation.agent_command、agent_launch 和 `basic_wiki-tool` 的 Pi ToolServer/bridge 协议，顺序启动 Lead/Tuner/Assembler/Curator/Challenger。每次会话都保存 prompt、原生 session、registered 握手、工具调用和结构化 handoff。Analyzer 的功能实现从 `modes/ptomni/pto_analyzer` 导入，不复制 Basic 目录。

**验收标准：**

- 每次角色调用使用独立 prompt 和明确 tool_scope；不会复用上一个角色的对话上下文。
- Analyzer specs 在 Profile 生成前可以注册，但实际调用必须绑定本 Round 的 ProfileRef；ToolServer 串行处理调用并保存 terminal result。
- Tuner/Assembler 的 Agent cwd 绑定指定 workspace；Lead/Curator/Challenger 不获得 Candidate workspace。
- Agent 正常退出、启动失败、SIGTERM、无效 handoff 都会关闭工具 socket、归档会话并返回可恢复状态。

**验证：** 用 fake Pi process 检查 argv、cwd、session-dir、socket、工具 scope 和 cleanup；模拟超时、SIGTERM、损坏 JSON 和一次 handoff 修正；参考 basic_wiki-tool/tests/test_mode.py 的生命周期测试。

**依赖：** Task 3、Task 4。

**可能文件：** modes/ptomni/role_session.py、modes/ptomni/tools.py、modes/ptomni/bridge/pi_analyzer.ts、modes/ptomni/analyzer_manifest.json、modes/ptomni/prompts.py、modes/ptomni/tests/test_role_session.py、modes/ptomni/tests/test_pi_bridge.py。

**规模：** M（最多 5 个主要实现文件，测试可拆分）。

#### Task 7：实现 Host 单 Round 骨架

**描述：** 在 host.py 中实现从 RunState 到 Lead、Profile、Tuner、Assembler、Curator 的顺序调用，先接 fake RoleSession/Runner，完成阶段推进和错误降级。不要在本任务中实现 Wiki 或 Analyzer 解析。

**验收标准：**

- 首轮顺序为 Lead→Parent combined Profile→三个 Tuner→Assembler→Curator；角色按顺序运行。
- Profile 失败、Tuner 失败、Assembler 无效和 Curator 失败分别留下结构化状态，不伪造成功。
- Host 只用 RunnerAdapter 执行动作，记录完整 Round Archive。

**验证：** 运行 test_host_round.py 的 happy path、Profile failure、预算耗尽、Agent failure、Curator retry 场景；断言动作调用顺序和每个阶段的文件输出。

**依赖：** Task 4、Task 5、Task 6。

**可能文件：** modes/ptomni/host.py、modes/ptomni/tests/test_host_round.py、modes/ptomni/tests/fixtures/round_inputs.json。

**规模：** M（3 个主要文件）。

#### Task 8：接入 fork、Candidate 身份和 Tuner/Assembler workspace 视图

**描述：** 把真实 workspace 生命周期接入 Host：每个 Tuner 从同一 Parent fork 一次，Assembler 需要修改时由 Host fork 临时 workspace；生成只读 Assembler dossier，包含 Tuner 代码快照、diff 和记录。

**验收标准：**

- 三个首轮 Tuner 的 parent_workspace 都相同；后续选择的每个 Tuner 仍各自独立。
- Assembler 无需组合时不产生多余 fork；组合时只得到 Host 创建的临时 workspace。
- Tuner 结果不主动暴露同轮其他 Tuner 路径；Assembler dossier 能核对每份 Candidate source manifest 和 diff。

**验证：** 用 fake workspace registry 检查 fork 次数、parent 关系、候选 digest；确认 dossier 只读、源文件哈希稳定，且不会改变 Tuner workspace。

**依赖：** Task 5、Task 7。

**可能文件：** modes/ptomni/host.py、modes/ptomni/records.py、modes/ptomni/tests/test_workspace_views.py、modes/ptomni/tests/fixtures/dossiers。

**规模：** M（4 个主要文件）。

#### Task 9：实现首轮固定团队与后续 Lead 动态选择

**描述：** 把 RoundPlan 选择规则落入 Host：首个优化 Round 强制三种 Tuner；后续完全采用 Lead 的有效组合，不自动增减或引导人数，并保存 Lead 的原始计划和 Host 校验结果。

**验收标准：**

- 首轮缺少任一专长、重复专长或添加未知角色都会被拒绝。
- 后续单 Tuner、多个 Tuner、任意合法组合均原样执行；Host 不写默认人数、不排序、不做推荐。
- Lead 没有 Tuner 的计划被明确结束/拒绝，不创建空 Round。

**验证：** 用参数化 CPU 测试覆盖三种首轮错误和后续所有合法组合；检查 Prompt 文本没有人数偏向，RoundPlan 原文和规范化结果均可追溯。

**依赖：** Task 1、Task 7、Task 8。

**可能文件：** modes/ptomni/contracts.py、modes/ptomni/host.py、modes/ptomni/prompts.py、modes/ptomni/tests/test_team_selection.py。

**规模：** M（4 个主要文件）。

#### Checkpoint B：无 Guidance 的完整 Team 闭环

- [ ] Task 5–9 完成。
- [ ] fake Runner 下首轮三 Tuner 和后续任意 Lead 组合均可完成一轮。
- [ ] fork、dossier、Assembler 组合 workspace 和 Curator 记录可恢复。

### 阶段 2：角色交付与辅助角色

#### Task 10：实现 Tuner handoff、Evaluate 记录和策略违规记录

**描述：** 让 Tuner 在自己的 workspace 产生结构化 ExperimentResult；Host 从 PTOBench Event 重新填充事实字段，检查修改范围、Evaluate 引用、Candidate manifest 和失败状态，并记录直接 CLI 造成的未授权动作。

**验收标准：**

- Tuner handoff 能清楚记录做了什么、为什么、观察和不确定性。
- 没有通过 Evaluate 的候选不能交给 Assembler 作为已验证候选；失败候选保留但不成为 Parent。
- 未授权 Profile/Evaluate/其他 workspace 操作被写入 policy_violations.jsonl，已消耗动作不被伪造回滚。

**验证：** 使用 fake Agent 输出和 fake Event 覆盖 pass/fail/incomplete/越权；检查 Candidate source manifest 与 Event candidate digest 一致。

**依赖：** Task 5、Task 6、Task 8。

**可能文件：** modes/ptomni/records.py、modes/ptomni/host.py、modes/ptomni/tests/test_tuner_handoff.py、modes/ptomni/tests/fixtures/experiment_outputs.json。

**规模：** M（4 个主要文件）。

#### Task 11：实现 Assembler 直接选择与组合候选

**描述：** 让 Assembler 比较所有入选 Tuner 的方案，平衡 correctness、可比性能、兼容性、证据质量和集成风险；实现选择已有 Candidate 与临时 workspace 组合两条路径，保持无偏向。

**验收标准：**

- Assembler 可以选择已有、性能最好但解释较弱的 Candidate，也可以选择性能略低但证据/兼容性更好的 Candidate，理由均可记录。
- 组合 Candidate 只在实际修改并通过 Evaluate 后进入下一轮；组合失败不覆盖当前 Parent。
- Assembler 的最终决定、源 Candidate、组合尝试和下一轮 Parent 都有结构化引用。

**验证：** 用三个 Tuner fake 结果覆盖直接选择、成功组合、组合失败、无可交付候选；检查 Host 不根据“是否组合”预设分支。

**依赖：** Task 8、Task 10。

**可能文件：** modes/ptomni/host.py、modes/ptomni/records.py、modes/ptomni/tests/test_assembler.py、modes/ptomni/tests/fixtures/assembler_inputs.json。

**规模：** M（4 个主要文件）。

#### Task 12：实现 Curator 长期记忆和 Challenger 触发

**描述：** 实现每 Round 固定 Curator、按条件 Challenger、Case Memory 原子更新和只读输入边界。Curator 失败只能重试记忆整理，Challenger 不创建 workspace、不执行硬件动作。

**验收标准：**

- 每个已开始 Round 恰好有一次 Curator 逻辑调用；失败状态可恢复且不会重复 Profile/Evaluate。
- CASE_MEMORY.md 追加/更新本轮分析、修改、结果、Assembler 决定、失败/未知、经验和来源引用，旧条目不丢失。
- 没有具体 trigger 时不调用 Challenger；有冲突/风险时能保存 review 和建议。

**验证：** 覆盖正常、实验失败、预算耗尽、Curator 无效输出、记忆写入失败、Challenger 触发/不触发；检查恢复只执行 Curator。

**依赖：** Task 4、Task 6、Task 11。

**可能文件：** modes/ptomni/host.py、modes/ptomni/records.py、modes/ptomni/tests/test_curator_challenger.py、modes/ptomni/tests/fixtures/case_memory.md。

**规模：** M（4 个主要文件）。

### 阶段 3：接入现有 Wiki、Analyzer 和 Profile 读取

#### Task 13：接入冻结 Wiki 与有界 WikiReader

**描述：** 复用 basic_wiki-tool 的 inventory/freeze/verify 行为或等价的已验证实现，冻结 pto_wiki/pypto_wiki，并在 PTOmni 内实现基于 INDEX.md、Case 和设备/软件上下文的有界读取。

**验收标准：**

- prepare 生成只读 Wiki snapshot、manifest、source hash 和实际暴露引用。
- WikiReader 返回有限片段、来源和适用范围；无匹配、损坏、版本不适用都有明确状态。
- Tuner 可按需读取 Wiki，Lead 只收到 Host 选定片段；其他角色默认不自动注入整库。

**验证：** 运行 test_wiki_reader.py 的冻结/哈希/只读、关键词命中、无命中、版本过滤和 provenance 测试；复用 basic_wiki-tool 的 Wiki fixture 和 `resources.freeze_wiki/verify_wiki` 契约，不启动 Agent/NPU。

**依赖：** Task 3、Task 6。

**可能文件：** modes/ptomni/wiki_reader.py、modes/ptomni/runner.py、modes/ptomni/prompts.py、modes/ptomni/tests/test_wiki_reader.py。

**规模：** M（4 个主要文件）。

#### Task 14：接入现有 PTOAnalyzer ToolSession

**描述：** 实现 PTOmni 的薄 AnalyzerAdapter，把 Host 授权的确切 Profile Event 映射为现有 `ProfileRef.from_event` / `ProfileArchive` / `open_toolset`；复用已验证的 ToolServer/bridge 传输，不复制 `modes/basic_wiki-tool/pto_analyzer`，不创建第二个 Analyzer Server。manifest 记录功能源文件身份、工具路由和 specs。

**验收标准：**

- Compute/Dataflow/Schedule 各只看到自身三个工具；Lead、Curator、Challenger 默认没有 Analyzer。
- `registered` 握手必须验证所有九个静态 specs 的 names/active_names；缺少或未激活工具时该角色会话失败或明确降级。
- 结果必须保留 `profile.event_id`、`candidate_sha256`、tool_call_id 和 terminal status；Cursor 只能在同一 ToolSession 中续读。
- Tuner 只能打开 Host 绑定的 shared Profile；Assembler 只能打开获授权且 Candidate digest 匹配的组合 Profile。
- Tool 调用、摘要、Cursor、source coverage、limitations 和错误都写入 Round 记录；工具调用不增加硬件动作。

**验证：** 运行 `modes/ptomni/pto_analyzer/tests/test_toolset.py`、`modes/basic_wiki-tool/tests/test_analyzer_adapter.py`、`modes/basic_wiki-tool/tests/test_pi_bridge.py` 的相关 fixture/协议测试；新增 PTOmni Adapter/bridge 测试，检查九个工具规格、角色路由、Profile identity、Cursor、注册握手、取消/中断和只读性；比较两份 Analyzer 的 Stage 6 核心结果，不重新实现或修改诊断器。

**依赖：** Task 2、Task 6、Task 7、Task 13。

**可能文件：** modes/ptomni/analyzer_adapter.py、modes/ptomni/tools.py、modes/ptomni/bridge/pi_analyzer.ts、modes/ptomni/analyzer_manifest.json、modes/ptomni/role_session.py、modes/ptomni/tests/test_analyzer_adapter.py、modes/ptomni/tests/test_pi_bridge.py、modes/ptomni/tests/fixtures/analyzer_registration.json。

**规模：** M（最多 5 个主要实现文件，测试可拆分）。

#### Task 15：实现绑定 Event 的原始 Profile Reader

**描述：** 在 Analyzer 之外增加 Host ProfileReader，使用现有 ProfileArchive 的受保护 artifact 索引按 EventRef 和允许的 selector 返回只读、限量内容；不暴露任意路径或整个归档根目录。ProfileReader 与 Analyzer 共用身份校验，但不重复实现 Profile 解析。

**验收标准：**

- 所有角色都能按需读取相关 Event 的原始片段，但必须先通过 Session/Event/Candidate/protection/hash 校验。
- 错误 Event、错误 Candidate、越界 selector、未索引文件和损坏文件会被拒绝或明确标记。
- 原始读取不默认进入 Prompt，所有读取均写入 profile_reads.jsonl。

**验证：** 用已有 Profile fixture 覆盖身份、路径、哈希、空文件、分页和只读；确认不产生硬件动作、不修改归档。

**依赖：** Task 2、Task 5、Task 14。

**可能文件：** modes/ptomni/profile_reader.py、modes/ptomni/host.py、modes/ptomni/tests/test_profile_reader.py、modes/ptomni/tests/fixtures/profile_reads.jsonl。

**规模：** M（4 个主要文件）。

#### Checkpoint C：Guidance 完整接入

- [ ] Task 13–15 完成。
- [ ] Wiki snapshot、Analyzer ToolSession 和原始 Profile Reader 都通过 CPU fixture。
- [ ] Tuner 使用共享 Parent Profile；Assembler 额外诊断只绑定组合 Candidate；不产生重复硬件采集。

### 阶段 4：收尾、归档与验证

#### Task 16：完成 prepare/run/collect 和会话归档

**描述：** 把配置、Wiki/Analyzer manifest、角色会话、Round 记录、CASE_MEMORY.md、工具调用、Profile reads、policy violations 和错误记录接入方法协议的 prepare/collect。所有归档声明符合 Launcher 的 records/archives 约束。

**验收标准：**

- prepare 只冻结不会再改变的 Prompt、profile、mode、Wiki 和 Analyzer manifest；运行中 Round 记录在 collect 冻结。
- collect 在正常退出、预算耗尽、中断、方法错误和 Curator 未完成时都保留可恢复信息。
- 归档没有覆盖 PTOBench Session、Event、baseline、final result 或认证信息；重复 collect 不重复注册 prepare archive。

**验证：** 运行 test_runner_protocol.py 和 fake Launcher 生命周期；模拟 SIGTERM、预算耗尽、Mode source changed、收集失败，检查记录完整性和保护 manifest。

**依赖：** Task 3、Task 4、Task 6、Task 12、Task 13、Task 14、Task 15。

**可能文件：** modes/ptomni/runner.py、modes/ptomni/host.py、modes/ptomni/records.py、modes/ptomni/tests/test_collection.py、modes/ptomni/tests/fixtures/collection。

**规模：** M（5 个主要文件）。

#### Task 17：补齐 CPU 集成测试与回放

**描述：** 建立不启动 Agent/NPU 的 Host fake integration，覆盖首轮三 Tuner、后续动态团队、共享 Profile 身份、Assembler 两条路径、Curator 记忆、Challenger 触发、Wiki 和 Analyzer 接线。

**验收标准：**

- 一次 fake Run 可以连续完成至少两个 Round，下一轮能按需读取上一轮目录和 Case Memory。
- 每个 PTOBench 动作只由 fake Runner 记录一次；Curator 重试不会增加动作数。
- 所有角色结果、来源引用和候选选择可从归档重建。

**验证：** 运行 modes/ptomni/tests/test_integration_fake.py；对 Round 记录做 JSON schema/引用完整性检查；对已有 PTOAnalyzer fixture 做离线回放，确认哈希和结果不变。

**依赖：** Task 9、Task 11、Task 12、Task 13、Task 14、Task 16。

**可能文件：** modes/ptomni/tests/test_integration_fake.py、modes/ptomni/tests/conftest.py、modes/ptomni/tests/fixtures/fake_run、modes/ptomni/contracts.py。

**规模：** M（4 个主要文件/目录）。

#### Task 18：受控真实 PTOBench CLI 验收

**描述：** 在固定 Case、固定 Pi profile 和明确硬件预算下运行一个代表性 Session，验证真实 fork/profile/evaluate、Agent sandbox、角色会话、Event 绑定、Run 收尾和最终 finish。只做工程闭环验收，不宣称效果统计。

**验收标准：**

- 首轮真实运行按顺序完成 Parent combined Profile、三个 Tuner、Assembler 和 Curator，所有 Event 可追溯。
- 至少验证一次 Assembler 直接选择和一次组合路径中的一条；组合 Candidate 通过性由 PTOBench Evaluate 决定。
- Session 结束后可以从 PTOBench final result、method_collection 和 PTOmni Round Archive 重建实际流程，且没有越权访问或残留 Agent socket。

**验证：** 在有设备和授权的环境执行一例；检查 Session events.jsonl、protection manifest、method_collection.json、Round 文件、Case Memory、Analyzer calls 和 launcher_result.json；记录耗时与动作预算，不把单例作为性能结论。

**依赖：** Task 2、Task 5、Task 6、Task 16、Task 17。

**可能文件：** modes/ptomni/tests/test_real_session.py、modes/ptomni/plans/1118/acceptance.md、运行产生的外部 Session 记录。

**规模：** M（2 个测试/验收文件；运行产物在 Session 输出目录）。

#### Task 19：完成实现审计和文档同步

**描述：** 以 1112 架构文档为准做最终边界审计，核对代码、记录字段、角色权限、公共运行时改动和非目标；只更新实现文档或补缺测试，不扩大范围。

**验收标准：**

- 文档与代码一致：首轮三 Tuner、后续完全由 Lead 决定、Tuner 串行、Curator 每轮一次、Challenger 按需、Assembler 选择/组合无偏向。
- 文档明确 PTOmni 模块与 PTOBench 公共改动边界，且没有重复实现 PTOAnalyzer 或第二套事实账本。
- 没有把已删除的诊断能力、过时路径或未经验证的强隔离承诺写回计划/实现。

**验证：** 运行全套 PTOmni CPU 测试、相关 PTOBench isolation/method 测试和 git diff --check；人工核对所有 Round 记录引用和本计划验收项。

**依赖：** Task 18。

**可能文件：** modes/PTOmni/design_docs/1112/PTOmni_整体架构设计_2026-11-12.md（仅在确有偏差时）、modes/ptomni/README.md、modes/ptomni/tests/test_docs_contract.py。

**规模：** S（最多 3 个主要文件）。

#### Checkpoint D：可投入使用的首版

- [ ] Task 16–19 完成。
- [ ] CPU 测试、隔离测试和受控真实 Session 均通过。
- [ ] 能从 PTOBench Event + PTOmni Round Archive + CASE_MEMORY.md 重建一次 Run。
- [ ] 没有未处理的高风险错误、残留 socket、未声明归档或无法解释的 Candidate 选择。

## 10. 依赖图与并行边界

依赖关系：

    Task 1
      ├── Task 2 ── Task 3
      └── Task 4
    Task 3 + Task 4 ── Task 5 ── Task 7 ── Task 8 ── Task 9
                         └──── Task 6 ────────────────┘
    Task 8 + Task 10 ── Task 11 ── Task 12
    Task 3 + Task 6 ── Task 13
    Task 2 + Task 6 + Task 7 + Task 13 ── Task 14 ── Task 15
    Task 9 + Task 11 + Task 12 + Task 13 + Task 14 + Task 15 ── Task 16
    Task 16 + earlier CPU work ── Task 17 ── Task 18 ── Task 19

可以并行的工作：

- Task 13 的 Wiki Reader 与 Task 10 的 Tuner handoff 可以在 Host Round 骨架完成后并行。
- Task 14 的 Analyzer Adapter 与 Task 15 的 Profile Reader 可以在 EventRef 契约稳定后并行。
- 各自的 CPU fixture 测试可以与对应实现并行编写，但不能在接口契约未冻结前各自定义字段。

必须串行的工作：

- 公共运行时接入必须先于真实隔离 Mode 验收。
- RunnerAdapter 必须先于真实 Host 动作。
- fork/身份管理必须先于 Assembler dossier。
- Parent Profile 必须先于 Tuner Analyzer。
- Assembler 组合验证必须先于 current_candidate 更新。
- Curator 成功必须先于 Round closed。

## 11. 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| 隔离运行时只复制顶层文件 | 首次运行 import 失败 | Task 2 明确递归/显式复制 PTOAnalyzer 包，并用真实临时运行时测试 |
| 公共 CLI 不识别角色 | 无法做到绝对动作隔离 | 首版使用 Host 授权、Prompt、Event 检查和违规记录；不声称强安全边界 |
| 角色输出不是结构化 JSON | Round 无法继续 | 每角色结果有固定 schema，最多一次修正调用；保留原始输出 |
| Profile 失败或预算不足 | Tuner 没有新诊断证据 | 不静默复用旧 Profile；记录失败并结束/暂停本轮 |
| Profile 与 Candidate 不匹配 | Analyzer 可能误导 | ProfileRef/ProfileArchive 身份校验失败即拒绝，不扫描其他归档 |
| Assembler 组合破坏 correctness | 错误 Candidate 进入下一轮 | 组合 Candidate 强制 Evaluate；失败保留但不更新 current_candidate |
| Curator 写入失败 | Round 无法关闭 | 原子写入、保留上一版记忆、只重试 Curator，不重放硬件 |
| Session 被中断 | 事件与角色记录不完整 | 复用 Launcher cleanup；collect 归档已提交 Event 和待整理状态 |
| Wiki 目录版本变化 | 角色看到不一致资料 | prepare 冻结 manifest/hash，运行中 verify，不接受静默切换 |
| 多个 Tuner 共享 Shell | 可能主动看到其他目录 | 不主动暴露路径、使用独立 fork 和 dossier；明确不承诺强隔离 |
| 复制 Basic 代码导致重复维护 | 后续修复分叉 | 优先复用现有 transport/resource 逻辑，只在运行时边界必要处保留薄 Adapter |

## 12. Definition of Done

实现被视为完成必须同时满足：

- PTOmni 作为 ptomni Mode 通过四个方法协议入口运行。
- 首轮三 Tuner、后续 Lead 动态选择、顺序执行、独立 fork 和 Assembler 选择/组合均可验证。
- Parent combined Profile 在 Tuner 修改前只采集一次；Tuner Analyzer 绑定同一 Event；Assembler 额外诊断按需且绑定正确 Candidate。
- Curator 每 Round 一次并维护 CASE_MEMORY.md；Challenger 只按 trigger 调用。
- Wiki 是冻结的只读快照；原始 Profile 可按需、绑定身份、只读查看。
- PTOBench Event/预算/正确性/clean latency 不被 PTOmni 重算或改写。
- CPU fake integration、现有 Analyzer fixture、隔离测试和至少一个受控真实 Session 通过。
- 收尾归档可重建 Run，失败和中断不会导致重复硬件动作。

## 13. 待实施前确认的细节

这些问题不改变本计划的总体顺序，但在 Task 3/6 开始前需要从当前 Pi profile 和运行环境确定：

1. Role Session 是否继续使用当前 Pi backend；若更换 backend，只替换 Role Session Adapter，不改变 Host/Runner 契约。
2. 结构化 handoff 采用 workspace 下的 .ptomni/result.json、Pi stdout JSON，还是二者兼容；首版应选一个主路径并保留原始 stdout。
3. Assembler dossier 的代码快照大小上限，以及大文件只保留 manifest/diff 的规则。
4. 真实验收 Case、硬件动作预算和正式 finish 的具体配置。
5. 运行环境是否已有对 ptobench-agent 的 Session runs_root 遍历权限。

这些是实现参数，不应演变成新的服务、数据库或角色调度系统。
