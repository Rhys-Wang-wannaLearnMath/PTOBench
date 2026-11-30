# PTOBench-40 正式实验安排

- **评测集**：`PTOBench-40`（`cases.csv`，40 Case）
- **统一底座**：`Pi`（`profile_strategy: combined`，`LLM_API=openai-responses`，`LLM_REASONING=high`）
- **统一预算**：每 Case `max_hardware_actions = 60`（`evaluate`/`profile` 共享，`fork = 0`）+ `finish_actions = 1`（独立洁净终验）
- **5 个模型**：`gpt-6.2-astra`、`gpt-6.2-sol`、`deepseek-flash`（`DeepSeek-V4.1-Flash`，默认主锚点）、`qwen4-max`、`qwen3.8-flash`

| 阶段 | 实验内容 | Mode | 模型 | Case 数 | Runs |
| :--- | :--- | :--- | :--- | ---: | ---: |
| **E1** | 五模型主榜与分层评测 | `basic` | `gpt-6.2-astra`、`gpt-6.2-sol`、`deepseek-flash`、`qwen4-max`、`qwen3.8-flash` | 40 × 5 | 200 |
| **E2** | 单因子受控干预（复用 E1 的 `basic`） | `basic_wiki`、`basic_tool`、`basic_perfetto`、`cannbot` | 固定主锚点 `deepseek-flash`（若 E1 异常切 `gpt-6.2-sol`） | 40 × 4 | 160 |
| **E3** | 二阶段交互检验（取 E2 主指标更高的 Profiling 接口 $\text{Prof}^*$） | `basic_wiki-tool` 或 `basic_wiki-perfetto` | 同上 | 20–40 | 20–40 |
| **合计** | — | — | — | — | **380–400** |
