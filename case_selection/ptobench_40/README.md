# PTOBench-40：40-Case 核心评测集选样说明与完整清单

`PTOBench-40` 是从 `PTOBench` 全库 **311 个正式认证 Case（140 个独立结构 Stem）** 中，严格依据静态元数据与多维分层协议确定性筛选出的 **40-Case 核心评测集**。本选样过程完全基于只读静态特征与认证基线延迟，**零随机种子、零模型族凑数、零历史跑分或 Agent 加速比泄漏（Zero Cherry-Picking）**。

---

## 一、核心评测预算与目录说明

### 1. 最终硬件交互预算

- **每个 Case 最终选定的硬件交互预算为 `60` 次**（`budget.max_hardware_actions: 60`）：每次被接受的 `ptobench evaluate` 或 `ptobench profile` 消耗 1 次共享硬件交互额度（含失败或中断的已接受请求），`ptobench fork` 不消耗硬件交互额度；探索结束后统一额外执行 `1` 次独立洁净最终验证（`budget.finish_actions: 1`）。

### 2. 本目录文件说明

本目录仅保留 `PTOBench-40` 的最终选样结果与说明文档：
- `cases.csv`：标准 4 列选样清单（`case_id,granularity,operator_categories,device_count`）；
- `cases_detailed.csv`：扩展明细表（含基线延迟、代码规模、可调项数、输出张量与入选角色）；
- `selection_manifest.json`：全库 311 vs. `PTOBench-40` 的完整汇总统计与约束校验结果；
- `README.md`：选样规则、统计对照、三元组说明与逐条入选理由；
- `EXPERIMENTS.md`：正式实验安排（模型、Mode 与运行矩阵）。

### 3. 选样依据的只读权威数据源

选样结果完全基于以下只读权威元数据生成并完成全部约束校验：

1. `sealed_assets/case_metadata.json`：全库 311 个正式 Case 的 `granularity`（单标签）与 `operator_categories`（9 类多标签）。
2. `sealed_assets/<family>/<case>/certification.json`：核验 `status == "ready"`。
3. `sealed_assets/<family>/<case>/ref_performance.json`：提取卡数 `logical_workers` 与有效基线延迟 `median(samples_effective_us) / 1000.0`（单位 `ms`）。
4. `evaluator/tuning_policies.json`：统计每个 Case 中 `editable == true` 的开放可调项数 `n_editable_opts`。
5. `cases/<family>/<case>/case.json` 及 `public/candidate_seed/*.py`：统计可编辑 Python 文件数 `n_files`、非空非注释代码行数 `loc` 与输出张量 `correctness.outputs`。

---

## 二、准入漏斗与版本边界退选说明

### 1. 全库 311 Case 准入漏斗（规则 1）

| 阶段 | Case 数量 | 独立 Stem 数量 | 过滤 / 说明 |
| :--- | ---: | ---: | :--- |
| 全库正式评测集（`case_metadata.json`） | 311 | 140 | 100% 满足 `certification.status == "ready"` 且具备有效 `ref_performance.json` |
| 剔除微算子（`latency_ms < 0.30 ms`） | -75 | — | 仅延迟低于 `0.30 ms`（核启动开销主导，如 `rmsnorm_*`、`hc_post_*`、`token_embed`、`greedy_sample` 等） |
| 剔除微算子且弱控制面（`< 0.30 ms` 且 `opts < 3`） | -9 | — | `dispatch_{demo,flash,pro}`、`prefill_cp_zigzag_cp{2,4}_{demo,flash,pro}`（仅开放 2 个可调项且 `<0.30 ms`） |
| 剔除弱可编辑控制面（`n_editable_opts < 3`） | -4 | — | `prefill_cp_zigzag_cp8_{demo,flash,pro}`、`qwen3_32b_decode_scope1_tile`（仅开放 2 个可调项） |
| 剔除超长单次延迟（`latency_ms > 150.0 ms`） | -2 | — | `deepseek_v4_flash_mtp.prefill_cp_hca_cp4_pro`（`171.670 ms`）、`qwen3_14b.qwen3_14b_prefill`（`158.462 ms`） |
| **合格候选池（Eligible Pool）** | **221** | **108** | 满足 `ready`、`0.30 <= latency_ms <= 150.0`、`n_editable_opts >= 3` |
| **最终入选核心集（`PTOBench-40`）** | **40** | **40** | **1 Stem = 1 Case（零重复变体）**，包含 **27 个 `_pro` + 8 个单版本全尺寸 `base` + 5 个 `_flash`（0 个 `_demo`）** |

### 2. 边界冲突与 `_pro -> _flash` 自动退选明细（规则 4.1 & 第四节核验要求）

在全库准入与多卡三元组择优中，所有版本退选均严格遵循规则 4.1（`_pro > _flash > _demo`，绝不放宽 `150.0 ms` 硬门槛）：

1. **全库超过 `150.0 ms` 上限的变体冲突（共 2 例）**：
   - `deepseek_v4_flash_mtp.prefill_cp_hca_cp4_pro`：基线延迟为 **`171.670 ms > 150.0 ms`**，被硬门槛淘汰，该 Stem 自动退选至 `deepseek_v4_flash_mtp.prefill_cp_hca_cp4_flash`（`31.749 ms`）。由于同槽位（Context-Parallel 三元组）中 `prefill_cp_csa_cp{2,4,8}` 三卡位全部具备合格 `_pro`（`89.018 / 36.899 / 39.695 ms`）且文件数与代码量更高（`32 files / 7,053 LOC` vs. `27 files / 4,372 LOC`），最终 CP 三元组自然由全 `_pro` 的 `prefill_cp_csa_cp{2,4,8}` 胜出。
   - `qwen3_14b.qwen3_14b_prefill`（单卡子图，无 `_flash`/`_demo` 变体）：基线延迟为 **`158.462 ms > 150.0 ms`**，直接淘汰；Qwen3-14B 单卡整模型前向由 `model-level` 必选任务 `qwen3_14b.prefill_fwd`（`79.115 ms`）完整覆盖。
2. **入选集中 5 个 `_flash` Case 的逐一退选原因（均为全库 311 正式资产中不存在 `_pro` 变体）**：
   - **三元组 #1 的 4 卡与 8 卡成员** `deepseek_v4.prefill_layer_ep4_csa_flash`（`112.295 ms`）与 `deepseek_v4.prefill_layer_ep8_csa_flash`（`106.748 ms`）：在 `prefill_layer_ep{2,4,8}_csa` 整层 EP 扩展三元组中，2 卡 `prefill_layer_ep2_csa_pro` 基线延迟已达 **`146.590 ms`**（逼近 `150 ms` 上界），全库 311 正式认证目录中未收录 4 卡与 8 卡的 `_pro` 变体，故 2 卡选 `_pro`（`146.590 ms`），4 卡与 8 卡按规则 4.1 自动退选最高可用版本 `_flash`。
   - **8 卡子图槽位补充成员** `deepseek_v4.prefill_layer_ep8_swa_flash`（`97.277 ms`）与 `deepseek_v4.prefill_layer_ep8_hca_flash`（`94.141 ms`）：全库 8 卡子图中仅 `prefill_cp_csa_cp8_pro` 与 `prefill_moe_ep8_pro` 两个 Stem 存在 `_pro`（均已入选三元组 #2 和 #3），其余 7 个 8 卡 Stem 最高可用版本均为 `_flash`；此二者以 `19 files / 4,058 LOC` 位居剩余 8 卡候选前两名。
   - **单卡算子槽位成员** `deepseek_v4.sparse_attn_flash`（`1.244 ms`）：`deepseek_v4.sparse_attn` 在全库 311 目录中仅包含 `_flash` 与 `_demo` 两个变体（无 `_pro`），自动选取 `_flash`。

---

## 三、311 全库 vs. 旧 `formal_48` vs. `PTOBench-40` 三维分布对照

### 1. 维度一：粒度分布（Granularity）

| 粒度（Granularity） | 311 全库 Case 数（占比） | 221 合格池独立 Stem 数 | 旧 `formal_48`（占比） | **`PTOBench-40`（占比）** | 协议目标配额 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `operator-level` | 50 (16.08%) | 8 | 12 (25.00%) | **8 (20.00%)** | **8 (20.0%)** |
| `subgraph-level` | 251 (80.71%) | 95 | 32 (66.67%) | **27 (67.50%)** | **27 (67.5%)** |
| `model-level` | 10 (3.22%) | 5 | 4 (8.33%) | **5 (12.50%)** | **5 (12.5%)** |
| **合计（独立 Stem 数）** | **311（140 Stems）** | **108 Stems** | **48（仅 30 Stems）** | **40（40 Stems）** | **40（40 Stems）** |

### 2. 维度二：卡数分布（Device Count）

| 卡数（Device Count） | 311 全库 Case 数（占比） | 221 合格池独立 Stem 数 | 旧 `formal_48`（占比） | **`PTOBench-40`（占比）** | 协议目标配额 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `1 NPU` | 210 (67.52%) | 68 | 11 (22.92%) | **20 (50.00%)** | **20 (50.0%)** |
| `2 NPU` | 54 (17.36%) | 22 | 19 (39.58%) | **10 (25.00%)** | **10 (25.0%)** |
| `4 NPU` | 24 (7.72%) | 9 | 10 (20.83%) | **5 (12.50%)** | **5 (12.5%)** |
| `8 NPU` | 23 (7.40%) | 9 | 8 (16.67%) | **5 (12.50%)** | **5 (12.5%)** |
| **合计** | **311 (100.0%)** | **108** | **48 (100.0%)** | **40 (100.0%)** | **40 (100.0%)** |

### 3. 维度三：9 类算子类别分布（Operator Category，多标签统计）

| 算子类别（Category） | 类别属性 | 311 全库 Case 数（占比） | 旧 `formal_48`（占比） | **`PTOBench-40`（占比）** | 协议目标约束 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `matmul` | 核心 7 类 | 220 (70.74%) | 39 (81.25%) | **29 (72.50%)** | `45%–75%`（18–30） |
| `indexing` | 核心 7 类 | 143 (45.98%) | 34 (70.83%) | **25 (62.50%)** | `45%–75%`（18–30） |
| `normalization` | 核心 7 类 | 197 (63.34%) | 22 (45.83%) | **23 (57.50%)** | `45%–75%`（18–30） |
| `attention` | 核心 7 类 | 119 (38.26%) | 21 (43.75%) | **22 (55.00%)** | `45%–75%`（18–30） |
| `selection` | 核心 7 类 | 87 (27.97%) | 36 (75.00%) | **21 (52.50%)** | `45%–75%`（18–30） |
| `elementwise` | 核心 7 类 | 144 (46.30%) | 24 (50.00%) | **18 (45.00%)** | `45%–75%`（18–30） |
| `communication` | 核心 7 类 | 80 (25.72%) | 35 (72.92%) | **18 (45.00%)** | `45%–75%`（18–30） |
| `softmax` | 长尾保护类 | 38 (12.22%) | 2 (4.17%) | **4 (10.00%)** | **`>= 4`** |
| `reduction` | 长尾保护类 | 16 (5.14%) | 1 (2.08%) | **4 (10.00%)** | **`>= 3`（达成优选 `>= 4`）** |

### 4. 复杂度、延迟分位数与旧 `formal_48` 重合度统计

| 统计指标 | 311 全库 | `PTOBench-40` | 说明 |
| :--- | ---: | ---: | :--- |
| 基线延迟 `latency_ms`（Min / P25 / Median / P75 / Max） | `0.006 / 0.274 / 1.200 / 8.168 / 171.670` | **`0.317 / 2.207 / 11.243 / 42.100 / 146.590`** | 100% 落入 `[0.30, 150.0] ms` |
| 可编辑代码行数 `loc`（Min / P25 / Median / P75 / Max） | `23 / 210 / 393 / 1115 / 6613` | **`71 / 275 / 892 / 2523 / 6418`** | 中位代码量提升 **2.27×**（均值 `1,654` 行） |
| 可编辑文件数 `n_files`（Min / Median / P75 / Max / Mean） | `1 / 1.0 / 7.0 / 22 / 4.80` | **`1 / 7.0 / 11.75 / 22 / 7.78`** | 中位文件数从 `1` 提升至 `7` |
| 开放可调项 `n_editable_opts`（`2` / `3` / `4`） | `13 / 95 / 203` | **`0 / 22 / 18`** | 100% 满足 `n_editable_opts >= 3` |
| 与旧 `formal_48` 重合度 | — | 精确 Case 重合 **14**（35.0%），Stem 重合 **19**（47.5%） | 剔除旧集 18 行重复变体，将 5 个旧 Stem 升级为 `_pro`，并新增 **21 个全新独立结构 Stem** |

---

## 四、粒度 × 卡数去混淆交叉矩阵（规则 3.2）

格式说明：单元格内依次为 **`PTOBench-40` 入选数**（括号内为 `311 全库 Case 数 / 221 合格池独立 Stem 数`）。

| 粒度 \ 卡数 | `1 NPU` | `2 NPU` | `4 NPU` | `8 NPU` | 行合计 | 去混淆设计作用 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`operator-level`** | **7** *(38 / 7)* | **1** *(6 / 1)* | **0** *(3 / 0)* | **0** *(3 / 0)* | **8 (20.0%)** | 合格池全部 8 个独立算子 Stem 100% 全取（含单卡采样 `sample_pro` 与双卡 `lm_head_tp2_pro`） |
| **`subgraph-level`** | **12** *(171 / 60)* | **5** *(39 / 17)* | **5** *(21 / 9)* | **5** *(20 / 9)* | **27 (67.5%)** | **唯一横跨 `1 / 2 / 4 / 8 NPU` 的粒度层**，支持无粒度混淆的受控多卡扩展对比 |
| **`model-level`** | **1** *(1 / 1)* | **4** *(9 / 4)* | **0** *(0 / 0)* | **0** *(0 / 0)* | **5 (12.5%)** | 全库全部 5 个独立整模型结构 100% 全员入选（单卡 Qwen3 Prefill + 4 个双卡整模型 `_pro`） |
| **列合计** | **20 (50.0%)** | **10 (25.0%)** | **5 (12.5%)** | **5 (12.5%)** | **40 (100.0%)** | 全局卡数精确满足 `20 : 10 : 5 : 5` |

---

## 五、3 组完整的同构 `2 → 4 → 8 NPU` 子图扩展三元组（规则 4.3）

全库 `subgraph-level` 的 9 组 `2 → 4 → 8 NPU` 候选三元组自然划分为三大并行架构范式（整层 Expert Parallelism、Context Parallelism 注意力层、独立 MoE Expert Parallelism 子图）。`PTOBench-40` 在三大范式中各选取优先级第 1 的类别同构三元组（共 9 个 Case）：

| 三元组编号与模式 | 并行范式 | `2 NPU` 成员（延迟 / 规模） | `4 NPU` 成员（延迟 / 规模） | `8 NPU` 成员（延迟 / 规模） | 同构算子类别（三卡位完全一致） | 版本状态说明 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Triple #1**<br>`deepseek_v4.prefill_layer_ep{2,4,8}_csa` | 整层 EP 扩展（Full-Layer EP） | `prefill_layer_ep2_csa_pro`<br>`146.590 ms` · `19f / 4566 LOC` | `prefill_layer_ep4_csa_flash`<br>`112.295 ms` · `19f / 4609 LOC` | `prefill_layer_ep8_csa_flash`<br>`106.748 ms` · `19f / 4099 LOC` | `matmul;attention;normalization;selection;elementwise;indexing;communication` | `ep2` 选 `_pro`；`ep4/ep8` 在 311 正式库中无 `_pro`，按规则 4.1 自动退选 `_flash` |
| **Triple #2**<br>`deepseek_v4_flash_mtp.prefill_cp_csa_cp{2,4,8}` | 上下文并行层（Context Parallelism） | `prefill_cp_csa_cp2_pro`<br>`89.018 ms` · `10f / 2361 LOC` | `prefill_cp_csa_cp4_pro`<br>`36.899 ms` · `11f / 2369 LOC` | `prefill_cp_csa_cp8_pro`<br>`39.695 ms` · `11f / 2323 LOC` | `matmul;attention;normalization;selection;indexing;communication` | **3/3 全 `_pro`**（较旧 `formal_48` 补齐 `cp2_pro` 并将 `cp4/cp8` 升级为 `_pro`） |
| **Triple #3**<br>`deepseek_v4.prefill_moe_ep{2,4,8}` | 独立 MoE EP 子图（Standalone MoE EP） | `prefill_moe_ep2_pro`<br>`10.827 ms` · `7f / 804 LOC` | `prefill_moe_ep4_pro`<br>`11.622 ms` · `7f / 804 LOC` | `prefill_moe_ep8_pro`<br>`10.381 ms` · `7f / 806 LOC` | `matmul;selection;elementwise;indexing;communication` | **3/3 全 `_pro`**（全库唯一三卡位全 `_pro` 的独立 MoE EP 三元组） |

---

## 六、全部 40 个 Case 完整明细表与逐条入选理由

### A. `operator-level`（共 8 个：`1 NPU = 7`，`2 NPU = 1`）

| # | `case_id` | 卡数 | 版本 | 延迟 (ms) | 文件数 | `loc` | 可调项 | 输出张量 | 算子类别 | 逐条入选理由 |
| ---: | :--- | :---: | :---: | ---: | ---: | ---: | :---: | :--- | :--- | :--- |
| 1 | `deepseek_v4_flash_mtp.sample_pro` | 1 | `pro` | 1.975 | 1 | 432 | 4 | `sampled_ids` | `selection;elementwise` | **规则 2.2 必选组件**：直接输出采样 Token（`sampled_ids`）的算子代表，选取 `_pro` 最高版本 |
| 2 | `qwen3_14b.topk_select_k32` | 1 | `base` | 0.317 | 1 | 228 | 4 | `topk_values;topk_indices` | `selection` | 单卡合格算子 Stem 全取（7/7）；满足 `>=0.30 ms` 门槛的 Top-K 选择算子（`k1` 因 `0.267 ms` 被淘汰） |
| 3 | `deepseek_v4.decode_o_proj_grouped` | 1 | `base` | 0.399 | 1 | 94 | 4 | `attn_out` | `matmul` | 单卡合格算子 Stem 全取（7/7）；开放 4 项可调参数的分组输出投影矩阵乘算子 |
| 4 | `deepseek_v4.moe_combine_pro` | 1 | `pro` | 0.939 | 1 | 71 | 4 | `ffn_out` | `reduction;indexing` | 单卡合格算子 Stem 全取（7/7）；选取 `_pro`（`_demo` 仅 `0.053 ms` 已淘汰），并提供长尾 `reduction` 覆盖 |
| 5 | `deepseek_v3_2.deepseek_v3_2_decode_front_scope4_reduced` | 1 | `base` | 1.138 | 1 | 260 | 3 | `dispatch_buf` | `attention` | 单卡合格算子 Stem 全取（7/7）；DeepSeek-V3.2 Decode 注意力归约窗口算子 |
| 6 | `deepseek_v3_2.deepseek_v3_2_decode_front_scope4_full` | 1 | `base` | 16.013 | 1 | 233 | 3 | `dispatch_buf` | `attention` | 单卡合格算子 Stem 全取（7/7）；DeepSeek-V3.2 Decode 完整上下文窗口注意力算子（高负载 `16.013 ms`） |
| 7 | `deepseek_v4.sparse_attn_flash` | 1 | `flash` | 1.244 | 1 | 490 | 4 | `attn_out` | `attention` | 单卡合格算子 Stem 全取（7/7）；全库无 `_pro` 变体，按规则 4.1 选 `_flash`（`490 LOC` 最高复杂度单卡算子） |
| 8 | `deepseek_v4.lm_head_tp2_pro` | 2 | `pro` | 2.476 | 1 | 153 | 3 | `logits` | `matmul;communication` | **规则 2.2 必选组件** & 全库唯一合格双卡算子 Stem：直接输出词表 `logits` 的张量并行算子，选取 `_pro` |

### B. `subgraph-level`（共 27 个：`1 NPU = 12`，`2 NPU = 5`，`4 NPU = 5`，`8 NPU = 5`）

| # | `case_id` | 卡数 | 版本 | 延迟 (ms) | 文件数 | `loc` | 可调项 | 输出张量 | 算子类别 | 逐条入选理由 |
| ---: | :--- | :---: | :---: | ---: | ---: | ---: | :---: | :--- | :--- | :--- |
| 9 | `deepseek_v4.prefill_attention_csa_pro` | 1 | `pro` | 8.064 | 9 | 2107 | 4 | `x_out;kv_cache;cmp_kv;idx_kv_cache;idx_kv_scale` | `attention;normalization` | 单卡子图综合优先级 **#1**（`_pro`、`opts=4`、`9 files / 2,107 LOC`），CSA 压缩稀疏注意力前向子图 |
| 10 | `deepseek_v4_flash_dspark.prefill_csa_pro` | 1 | `pro` | 6.996 | 9 | 1789 | 4 | `x_out;kv_cache` | `normalization;indexing` | 单卡子图综合优先级 **#2**（`_pro`、`opts=4`、`9 files / 1,789 LOC`），DSpark CSA Prefill 子图且不叠加冗余 `matmul` |
| 11 | `deepseek_v4_flash_dspark.decode_hca_pro` | 1 | `pro` | 32.243 | 8 | 1293 | 4 | `x_out;kv_cache` | `attention` | 单卡子图综合优先级 **#3**（`_pro`、`opts=4`、`8 files / 1,293 LOC`、`32.243 ms`），HCA Decode 高负载注意力子图 |
| 12 | `deepseek_v4_flash_dspark.prefill_hca_pro` | 1 | `pro` | 10.863 | 7 | 1283 | 4 | `x_out;kv_cache` | `matmul;attention;normalization` | 单卡子图综合优先级 **#4**（`_pro`、`opts=4`、`7 files / 1,283 LOC`），HCA Prefill 多文件注意力子图 |
| 13 | `deepseek_v4.deepseek_v4_decode_swa` | 1 | `base` | 10.687 | 5 | 974 | 4 | `x_out` | `matmul;attention;elementwise;indexing` | 全库含 `elementwise` 的单卡子图中文件数与代码量 **#1**（`5 files / 974 LOC`），补齐单卡 SWA 滑窗注意力与核心类 `elementwise >= 45%` |
| 14 | `deepseek_v4.prefill_indexer_pro` | 1 | `pro` | 0.579 | 2 | 659 | 4 | `score;idx_kv_cache;idx_kv_scale;topk_idxs` | `matmul;normalization;softmax;elementwise` | **长尾 `softmax` 保护槽位 (1/4)**：`_pro`、`opts=4`、`2 files / 659 LOC`，Prefill 动态块索引器子图 |
| 15 | `deepseek_v4.decode_indexer_pro` | 1 | `pro` | 2.284 | 2 | 503 | 4 | `score;idx_kv_cache;topk_idxs` | `matmul;normalization;softmax;selection;elementwise;indexing` | **长尾 `softmax` 保护槽位 (2/4)**：`_pro`、`opts=4`、`2 files / 503 LOC`，Decode 稀疏块索引器子图 |
| 16 | `deepseek_v4.compressor_ratio4_pro` | 1 | `pro` | 0.801 | 1 | 277 | 4 | `kv;kv_state;score_state;kv_cache` | `matmul;normalization;softmax;elementwise;indexing` | **长尾 `softmax` 保护槽位 (3/4)**：压缩器系列中代码量第 1 的 `_pro` 子图（`277 LOC`），覆盖 4× KV 状态压缩 |
| 17 | `deepseek_v4.indexer_compressor_pro` | 1 | `pro` | 0.332 | 1 | 270 | 4 | `kv;kv_state;score_state;kv_cache` | `normalization;softmax;elementwise;indexing` | **长尾 `softmax` 保护槽位 (4/4)**：索引压缩器 `_pro` 子图（`270 LOC`），同时贡献 `softmax` + `elementwise` 且控制 `matmul <= 75%` |
| 18 | `deepseek_v3_2.deepseek_v3_2_decode_front_scope2` | 1 | `base` | 1.451 | 1 | 261 | 4 | `q_idx_full_i8_out;q_idx_scale_heads_out;weights_out;k_cache_idx_i8;k_cache_idx_scale` | `matmul;reduction` | **长尾 `reduction` 保护槽位 (2/4)**：全库仅有的 3 个合格单卡子图 `reduction` Stem 之一（`opts=4`、`261 LOC`） |
| 19 | `deepseek_v3_2.deepseek_v3_2_decode_front_scope3` | 1 | `base` | 5.148 | 1 | 158 | 4 | `topk_vals_out;topk_idx_out` | `matmul;reduction;selection;elementwise;indexing` | **长尾 `reduction` 保护槽位 (3/4)**：达成 `reduction >= 3` 硬指标，融合量化归约与 Top-K 路由选择（`5.148 ms`） |
| 20 | `deepseek_v4.moe_dispatch_combine_pro` | 1 | `pro` | 43.725 | 1 | 108 | 4 | `recv_expert_count;routed_y` | `reduction;elementwise;indexing` | **长尾 `reduction` 优选槽位 (4/4)**：达成优选目标 `reduction = 4`，单卡 MoE 分发合并 `_pro` 高负载子图（`43.725 ms`） |
| 21 | `deepseek_v4_flash_dspark.prefill_layer_hca_pro` | 2 | `pro` | 23.317 | 20 | 6418 | 3 | `hca_compress_state;...;x_next` (14 项) | `matmul;attention;normalization` | 2 卡子图剩余候选优先级 **#1**（`_pro`、`20 files / 6,418 LOC`，全评测集最大代码量），覆盖双卡 HCA 整层前向 |
| 22 | `deepseek_v4.prefill_layer_ep2_csa_pro` | 2 | `pro` | 146.590 | 19 | 4566 | 3 | `hca_cmp_kv_state;...;x_next` (11 项) | `matmul;attention;normalization;selection;elementwise;indexing;communication` | **扩展三元组 #1（`2 NPU` 端）**：整层 EP CSA 前向 `_pro`（`146.590 ms <= 150 ms`，`19 files / 4,566 LOC`） |
| 23 | `deepseek_v4_flash_mtp.prefill_cp_csa_cp2_pro` | 2 | `pro` | 89.018 | 10 | 2361 | 3 | `compress_state;...;x_out` (7 项) | `matmul;attention;normalization;selection;indexing;communication` | **扩展三元组 #2（`2 NPU` 端）**：上下文并行 CSA 注意力层 `_pro`（`89.018 ms`，补齐旧 `formal_48` 缺失的 CP2 起点） |
| 24 | `deepseek_v4.prefill_moe_ep2_pro` | 2 | `pro` | 10.827 | 7 | 804 | 3 | `x_next` | `matmul;selection;elementwise;indexing;communication` | **扩展三元组 #3（`2 NPU` 端）**：独立 MoE EP2 前向子图 `_pro`（`7 files / 804 LOC`） |
| 25 | `deepseek_v4_flash_dspark.lm_head_pro` | 2 | `pro` | 6.934 | 1 | 354 | 3 | `logits;sampled_ids` | `matmul;selection;communication` | **规则 2.2 必选组件**：全库唯一直接同时输出 `logits` 与 `sampled_ids` 的双卡融合词表头子图，选取 `_pro` |
| 26 | `deepseek_v4_flash_mtp.prefill_cp_csa_cp4_pro` | 4 | `pro` | 36.899 | 11 | 2369 | 3 | `compress_state;...;x_out` (7 项) | `matmul;attention;normalization;selection;indexing;communication` | **扩展三元组 #2（`4 NPU` 端）**：上下文并行 CSA CP4 `_pro`（较旧 `formal_48` 的 `_flash` 升级为 `_pro`） |
| 27 | `deepseek_v4.moe_ep_ep4_pro` | 4 | `pro` | 13.516 | 8 | 809 | 3 | `x_next` | `matmul;normalization;selection;elementwise;indexing;communication` | 4 卡子图剩余候选优先级 **#1**（`_pro`、`8 files / 809 LOC`），覆盖 4 卡 Decode 态归一化路由 MoE |
| 28 | `deepseek_v4_flash_mtp.prefill_cp_swa_cp4_pro` | 4 | `pro` | 41.558 | 7 | 1025 | 3 | `x_out;kv_cache` | `matmul;attention;normalization;indexing` | 4 卡子图剩余候选优先级 **#2**（`_pro`、`7 files / 1,025 LOC`、`41.558 ms`），补充 4 卡 CP 滑窗注意力子图 |
| 29 | `deepseek_v4.prefill_moe_ep4_pro` | 4 | `pro` | 11.622 | 7 | 804 | 3 | `x_next` | `matmul;selection;elementwise;indexing;communication` | **扩展三元组 #3（`4 NPU` 端）**：独立 MoE EP4 前向子图 `_pro`（较旧 `formal_48` 的 `_flash/_demo` 升级为 `_pro`） |
| 30 | `deepseek_v4.prefill_layer_ep4_csa_flash` | 4 | `flash` | 112.295 | 19 | 4609 | 3 | `hca_cmp_kv_state;...;x_next` (11 项) | `matmul;attention;normalization;selection;elementwise;indexing;communication` | **扩展三元组 #1（`4 NPU` 端）**：整层 EP4 CSA 前向（311 库无 `_pro`，按规则 4.1 选 `_flash`，`19 files / 4,609 LOC`） |
| 31 | `deepseek_v4_flash_mtp.prefill_cp_csa_cp8_pro` | 8 | `pro` | 39.695 | 11 | 2323 | 3 | `compress_state;...;x_out` (7 项) | `matmul;attention;normalization;selection;indexing;communication` | **扩展三元组 #2（`8 NPU` 端）**：上下文并行 CSA CP8 `_pro`（较旧 `formal_48` 的 `_flash` 升级为 `_pro`） |
| 32 | `deepseek_v4.prefill_moe_ep8_pro` | 8 | `pro` | 10.381 | 7 | 806 | 3 | `x_next` | `matmul;selection;elementwise;indexing;communication` | **扩展三元组 #3（`8 NPU` 端）**：独立 MoE EP8 前向子图 `_pro`（`7 files / 806 LOC`） |
| 33 | `deepseek_v4.prefill_layer_ep8_csa_flash` | 8 | `flash` | 106.748 | 19 | 4099 | 3 | `hca_cmp_kv_state;...;x_next` (11 项) | `matmul;attention;normalization;selection;elementwise;indexing;communication` | **扩展三元组 #1（`8 NPU` 端）**：整层 EP8 CSA 前向（311 库无 `_pro`，按规则 4.1 选 `_flash`，剔除旧集中重复 `_demo`） |
| 34 | `deepseek_v4.prefill_layer_ep8_swa_flash` | 8 | `flash` | 97.277 | 19 | 4058 | 3 | `x_next;kv_cache;...` (11 项) | `matmul;attention;normalization;selection;elementwise;indexing;communication` | 8 卡子图剩余候选优先级 **#1**（`19 files / 4,058 LOC`、`97.277 ms`，311 库无 `_pro`），8 卡整层 SWA 前向 |
| 35 | `deepseek_v4.prefill_layer_ep8_hca_flash` | 8 | `flash` | 94.141 | 19 | 4058 | 3 | `x_next;hca_cmp_kv_state;...` (11 项) | `matmul;attention;normalization;selection;elementwise;indexing;communication` | 8 卡子图剩余候选优先级 **#2**（`19 files / 4,058 LOC`、`94.141 ms`，311 库无 `_pro`），8 卡整层 HCA 前向，确保 `communication >= 45%` |

### C. `model-level`（共 5 个：`1 NPU = 1`，`2 NPU = 4`，全库 5 个独立结构 100% 入选）

| # | `case_id` | 卡数 | 版本 | 延迟 (ms) | 文件数 | `loc` | 可调项 | 输出张量 | 算子类别 | 逐条入选理由 |
| ---: | :--- | :---: | :---: | ---: | ---: | ---: | :---: | :--- | :--- | :--- |
| 36 | `qwen3_14b.prefill_fwd` | 1 | `base` | 79.115 | 2 | 1074 | 4 | `out` | `matmul;attention;normalization;elementwise` | **规则 2.1 必选整模型 (1/5)**：全库唯一单卡全词表 `model-level` Prefill 任务（`79.115 ms`，`opts=4`） |
| 37 | `deepseek_v4.synthetic_token_loop_decode_pro` | 2 | `pro` | 15.614 | 22 | 3876 | 3 | `...;logits;sampled_ids;...` (11 项) | `matmul;attention;normalization;selection;indexing;communication` | **规则 2.1 必选整模型 (2/5)**：直接吐出 `logits` 与 `sampled_ids` 的双卡 Decode Token Loop，选 `_pro`（`22 files / 3,876 LOC`） |
| 38 | `deepseek_v4.synthetic_token_loop_prefill_pro` | 2 | `pro` | 75.247 | 20 | 3441 | 3 | `...;logits;sampled_ids;...` (11 项) | `matmul;attention;normalization;selection;indexing;communication` | **规则 2.1 必选整模型 (3/5)**：直接吐出 `logits` 与 `sampled_ids` 的双卡 Prefill Token Loop，由旧集 `_flash` 升级为 `_pro`（`75.247 ms`） |
| 39 | `deepseek_v4_flash_dspark.dspark_prefill_pro` | 2 | `pro` | 99.420 | 14 | 3694 | 3 | `initial_hidden;intermediate_hidden;kv_caches;head_hidden` | `matmul;attention;normalization;selection;indexing;communication` | **规则 2.1 必选整模型 (4/5)**：补齐旧 `formal_48` 遗漏的 DSpark 主干双卡整模型 Prefill，选 `_pro`（`99.420 ms`） |
| 40 | `deepseek_v4_flash_dspark.dspark_drafter_pro` | 2 | `pro` | 36.589 | 14 | 2983 | 3 | `initial_hidden;intermediate_hidden;kv_caches;head_hidden` | `matmul;attention;normalization;selection;indexing;communication` | **规则 2.1 必选整模型 (5/5)**：DSpark 投机解码 Drafter 双卡整模型，选 `_pro`（`36.589 ms`，`14 files / 2,983 LOC`） |

---

## 七、选样约束校验汇总

| 断言项 | 校验条件 | 实测结果 | 状态 |
| :--- | :--- | :--- | :---: |
| 样本容量与 Stem 唯一性 | `len(selected) == 40` 且 `len(unique_stems) == 40` | `40 == 40`，零重复变体 | **PASS** |
| 认证状态核验 | 全部 `certification.json["status"] == "ready"` 且 `ref_performance` 就绪 | `40 / 40 ready` | **PASS** |
| 基线延迟与可编辑控制面 | 全部 `0.30 <= latency_ms <= 150.0` 且 `n_editable_opts >= 3` | 延迟 `[0.317, 146.590] ms`，可调项 `{3: 22, 4: 18}` | **PASS** |
| 粒度配额 | `{operator-level: 8, subgraph-level: 27, model-level: 5}` | `{8, 27, 5}` | **PASS** |
| 全局与去混淆卡数配额 | 全局 `{1: 20, 2: 10, 4: 5, 8: 5}`，子图内 `{1: 12, 2: 5, 4: 5, 8: 5}` | 完全精确匹配（同时 `op={1:7, 2:1}`, `model={1:1, 2:4}`） | **PASS** |
| 整模型与吐 Token 核心组件必选 | 5 个独立 `model-level` 结构 100% 入选；含 `sample`、`lm_head_tp2`、`dspark.lm_head` | 全部 100% 入选且均取 `_pro`（或唯一单版本） | **PASS** |
| 9 类算子全覆盖与防塌缩 | 9 类均 `> 0`，核心 7 类 `45%–75%`，`softmax >= 4`，`reduction >= 3` | 核心 7 类 `45.0%–72.5%`，`softmax = 4`，`reduction = 4` | **PASS** |
| 同构多卡扩展三元组 | `subgraph-level` 至少包含 3 组完整 `2 → 4 → 8 NPU` 同构三元组 | 包含 3 组完整类别同构三元组（覆盖 EP 整层 / CP 注意力层 / MoE EP） | **PASS** |
