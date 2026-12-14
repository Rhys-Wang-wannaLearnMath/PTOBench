# PTOBench-16 (`E2` Controlled Interventions) & Parallel-Run Idle Re-Verification Spec

## 1. `PTOBench-16` Stratified Subset (for `E2`)
- **Manifest**: `ptobench_16.json` (deterministic, score-blind 16-task mirror of `PTOBench-40`: `1/2/4/8 NPU = 8/4/2/2`, `Op/Subgraph/Model = 3/11/2`, all 9 categories, intact `2->4->8` MoE EP triplet `#24/#29/#32`, all 4 E3 cases `#11/#12/#24/#36`, median baseline CV `1.08%`).
- **Case ID lists**:
  - All 16 tasks: `ptobench_16_case_ids.txt`
  - 8 single-NPU tasks (4-way parallelizable): `ptobench_16_1npu_ids.txt` (`#01, #04, #11, #12, #13, #15, #19, #36`)
  - 8 multi-NPU tasks: `ptobench_16_multinpu_ids.txt` (`2-NPU`: `#08, #24, #25, #39`; `4-NPU`: `#26, #29`; `8-NPU`: `#31, #32`)

## 2. `E2` Experimental Matrix (80 New Runs on Anchor `deepseek-flash`, `LLM_REASONING=high`, `B=60`, `finish_actions=1`)
- **Reused from `E1` (0 new runs)**: `basic` (`deepseek-flash` on the 16 tasks)
- **5 New Modes to Run on `PTOBench-16` (16 tasks × 5 = 80 runs)**:
  1. `basic_wiki` (`Basic + Wiki`)
  2. `basic_tool` (`Basic + Diagnostics`)
  3. `basic_wiki-tool` (`Basic + Wiki + Diagnostics`)
  4. `cannbot` (`CANNBot`)
  5. `two-stage` (`modes/two-stage`, `Two-Stage Relay` — fresh-context Stage 2 starting from Stage 1's best valid snapshot using only remaining unused budget $B_{\text{rem}} = 60 - B_1$, total $\le 60$; run 2-task smoke check first)

## 3. Socket-Isolated Concurrency Mapping (`HiSiliconServer`: 4 Sockets / 192 Cores / 8 NPUs)
- **Single-NPU (4-way parallel, 1 NPU per physical Socket)**:
  - `W0`: NPU `1` + CPU `0-47` (affinity `0-23`)
  - `W1`: NPU `5` + CPU `48-95` (affinity `48-71`)
  - `W2`: NPU `4` + CPU `96-143` (affinity `96-119`)
  - `W3`: NPU `0` + CPU `144-191` (affinity `144-167`)
- **2-NPU (optional 2-way parallel ONLY if verified clean; otherwise serial)**:
  - Same-socket pairs: `(NPU 1, NPU 3)` on Socket 0 (`0-47`) and `(NPU 4, NPU 6)` on Socket 2 (`96-143`), or `(NPU 5, NPU 7)` on Socket 1 (`48-95`) and `(NPU 0, NPU 2)` on Socket 3 (`144-191`).
- **4-NPU & 8-NPU**: Run strictly **serial** on an idle node (avoid cross-socket HCCS contention).
- **Mandatory per-worker caps**: `CMAKE_BUILD_PARALLEL_LEVEL=16`, `MAKEFLAGS=-j16`, `OMP_NUM_THREADS=8`, never `sed` shared `modes/basic/.env` concurrently, pre-build `evaluator/.build` once before parallel launch, verify with a 2-way 3-min `npu-smi info` smoke before scaling to 4-way.

## 4. Mandatory Ledger for Final Serial Idle-Node Re-Verification
Every run executed while any other worker is active on the host MUST append one JSON line to:
`<experiment_root>/parallel_runs_for_idle_reverify.jsonl`

Schema:
```json
{
  "experiment": "E1 | E2",
  "mode": "basic | basic_wiki | basic_tool | basic_wiki-tool | cannbot | two-stage",
  "model": "deepseek-flash | MiniMax-M4 | gpt-6.2-sol | gpt-6.3-astra",
  "case_id": "deepseek_v4_flash_dspark.decode_hca_pro",
  "device_count": 1,
  "worker_id": "W0",
  "physical_npus": [1],
  "concurrency_level": 4,
  "run_dir": "/data2/.../runs/.../<session_id>",
  "best_snapshot_dir": "/data2/.../snapshots/.../<session_id>/snapshot_XXXXXX",
  "parallel_final_ms": 2.77,
  "parallel_speedup": 11.77,
  "idle_reverify_status": "pending",
  "idle_reverify_ms": null,
  "idle_reverify_speedup": null,
  "idle_reverify_result_path": null
}
```

Once all parallel waves finish, run a **single-process serial re-verification script** on an idle node that replays each `pending` entry's `best_snapshot_dir` under the **exact official Path-2 final verification protocol** (`5 warmup + 10 measured rounds`, External Evaluator, sealed comparator, fresh workspace) and records the certified `idle_reverify_ms` and `idle_reverify_speedup` back into the ledger.
