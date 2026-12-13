# Verifier 真实 GPU 验证与 vLLM 0.10.2 适配记录（2026-12-01）

本文档记录 `verifier` 模块在阿里云 NVIDIA A10 服务器上的首次真实权重 GPU 推理验证结果、联调中暴露并修复的 `vllm==0.10.2` / `transformers==4.57.3` 兼容性改动，以及上游 `HoT/self-consistency` 数据的当前对接状态。

---

## 1. 验证环境与模型配置

- **硬件环境**：NVIDIA A10（总可用显存 `22.06 GiB`，驱动 `580.126.09`，CUDA `13.0`）
- **软件环境**：Python `3.12.16`、`vllm==0.10.2`、`torch==2.8.0`、`transformers==4.57.3`、`tokenizers==0.22.2`、`huggingface-hub==0.36.2`、`logits-processor-zoo==0.2.1`
- **本地模型**：`launch/ThinkPRM-1.5B`（`Qwen2ForCausalLM`，BF16，`model.safetensors` 大小 `3,554,214,752` 字节，SHA-256 `2e3ba4a20f2807dcce8c6299ade0b4dc39c1e6e411a99912e8476d5f34913303`）
- **运行配置**（`verifier/examples/thinkprm.json`）：
  - `verifier.model`: `launch/ThinkPRM-1.5B`
  - `runtime.gpu_memory_gb`: `6.0`（按 `6.0 GiB / 22.06 GiB` 换算为 `gpu_memory_utilization = 0.27200734915689456`）
  - `runtime.max_model_len`: `8192`，`enable_prefix_caching`: `true`
  - `generation`: `n_verify=1`，`temperature=0.0`，`max_new_tokens=2048`，`decision_temperature=1.0`
  - `scoring.splitter`: `structured`
  - `selection.method`: `weighted_voting`

### 实测显存与引擎初始化开销
- vLLM V1 引擎初始化耗时 `14.26s`（含权重加载 `0.70s`、`torch.compile` `4.50s`、CUDA Graph 捕获 `6s`）
- `6.0 GiB` 预算下的实际显存分解：
  - 模型权重：`3.35 GiB`（`3.3461 GiB`）
  - PyTorch 激活峰值：`1.41 GiB`
  - CUDA Graph：`0.43 GiB`
  - 非 PyTorch 开销：`0.02 GiB`
  - 剩余用于 KV Cache：`1.23 GiB`（`45,984` tokens，支持 `8,192` 上下文 `5.61x` 并发）

---

## 2. 联调暴露的问题与兼容性改动

### 2.1 问题一：`transformers >= 5.0` 与 `vllm==0.10.2` 不兼容
- **现象**：未固定 `transformers` 版本时，pip 默认安装了 `transformers==5.24.1`，加载 `vllm` tokenizer 时报错：
  `AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended`
- **处理**：按上游 `HoT/self-consistency/requirements.txt` 固定 `transformers==4.57.3`，问题消除。

### 2.2 问题二：`vllm==0.10.2` 拒绝请求级 `SamplingParams(logits_processors=...)`
- **现象**：`ThinkPRM` 原两阶段实现第二阶段依赖 `logits_processor_zoo.vllm.MultipleChoiceLogitsProcessor` 对 `' Yes'` / `' No'` 做 1-token 约束解码：
  - 在 `vllm==0.10.2` 默认 V1 引擎下报错：`ValueError: vLLM V1 does not support per request user provided logits processors.`
  - 即使强制 `VLLM_USE_V1=0` 回退 V0 引擎，仍会在 `vllm/engine/llm_engine.py:675` 报错：`ValueError: Logits processors are not supported in multi-step decoding`。
- **代码改动**：
  1. **`verifier/third_party/ThinkPRM/prm/thinkprm.py`**：
     - 新增探测函数 `_supports_allowed_token_ids()`（第 26–27 行）与 `_supports_processed_logprobs()`（第 30–35 行），分别检测 `SamplingParams.__struct_fields__` 是否支持 `allowed_token_ids` 以及 `vllm.engine.arg_utils.EngineArgs.__dataclass_fields__` 是否支持 `logprobs_mode`。
     - 在 `ThinkPRM.__init__`（第 95–112 行）中，当检测到支持新版特性时，自动向 `LLM(...)` 传入 `logprobs_mode='processed_logprobs'`（确保返回掩码重归一化后的 `' Yes'` / `' No'` 对数概率）。
     - 在 `ThinkPRM.predict_correctness_batch`（第 434–456 行）中，当 `self._use_allowed_token_ids` 为真时，第二阶段 `SamplingParams` 改传 `allowed_token_ids=[self.correct_token_id, self.incorrect_token_id]`；否则仍沿用原有的 `logits_processors=[multiple_choice_processor]`，保持对旧版 `vllm==0.6.4.post1` 与单元测试 Mock 环境的完全兼容。
  2. **`tests/test_verifier.py`**：
     - 新增 `RuntimeAndExperimentTests.test_bundled_thinkprm_vllm_v1_allowed_token_ids_and_processed_logprobs`（第 518–574 行），覆盖 `logprobs_mode='processed_logprobs'` 透传与 `allowed_token_ids=[101, 102]` 约束解码路径。
     - 同步保留原 `test_bundled_thinkprm_two_stage_decision_tokens_and_truncation` 验证旧版 `logits_processors` 分支。
- **单测结果**：本地与服务器执行 `python -m unittest discover -s tests -v` 均 **44/44 通过**（本地 `0.026s`，服务器 `0.038s`）。

---

## 3. `verifier/examples` 实测结果

执行命令：
```sh
python -m verifier verify --config verifier/examples/thinkprm.json --input verifier/examples/candidates.jsonl --output verifier/predictions.jsonl
python -m verifier evaluate --predictions verifier/predictions.jsonl --labels verifier/examples/labels.jsonl --output verifier/report.json
```

### 3.1 总体评估指标（`report.json`）

| 指标 | 实测值 |
|---|---:|
| 题目数 (`n_questions`) | 8 |
| 候选池覆盖率 (`candidate_coverage`) | 1.00 (8/8) |
| Majority Voting 准确率 | **0.75** (6/8) |
| Weighted Voting 准确率 | **1.00** (8/8) |
| Best-of-N 准确率 | **1.00** (8/8) |
| 实际送审路径数 (`n_scored_paths`) | 22（总计 23 条路径，跳过 1 条空推理） |
| 截断路径数 / 截断率 | 0 / 0.0 |
| Prompt Tokens / Completion Tokens / Total Tokens | 3,903 / 19,486 / 23,389 |
| 平均每题 Total Tokens | 2,923.625 |

### 3.2 逐题对比与关键行为分析

| 题号 | 标准答案 | Majority Voting | Weighted Voting | Best-of-N | 置信度 (`top1_share` / `margin` / `max_path_score`) | 耗时 (s) | 说明 |
|---|---|---|---|---|---|---:|---|
| `demo_001` | `A` | `A` | `A` | `A` | `1.0` / `1.0` / `1.0` | 41.40 | 含首次模型加载与编译耗时 |
| `aqua_001` | `B` | `E` (错) | `B` (对) | `B` (对) | `1.0` / `1.0` / `1.0` | 9.75 | 多数投票被 2 条错误 `"E"` 误导，Verifier 正确纠偏 |
| `gsm8k_001` | `4` | `4` | `4` | `4` | `1.0` / `1.0` / `1.0` | 11.96 | 2 条 `"4"` 得 `1.0`，1 条 `"5"` 得 `0.0` |
| `math_001` | `7` | `7` | `7` | `7` | `1.0` / `1.0` / `1.0` | 9.98 | path 2 过程错误但蒙对 `"7"`，被准确打 `0.0` 分 |
| `svamp_001` | `15` | `15` | `15` | `15` | `1.0` / `1.0` / `1.0` | 7.69 | — |
| `aqua_002` | `A` | `B` (错) | `A` (对) | `A` (对) | `1.0` / `1.0` / `1.0` | 12.60 | path 2 (`answer=None`) 得 `1.0` 不参与选答；path 3 空白推理标 `empty_reasoning` 跳过模型 |
| `cmath_001` | `C` | `C` | `C` | `C` | `1.0` / `1.0` / `1.0` | 10.22 | 中文题，2 条 `"C"` 得 `1.0`，1 条 `"D"` 得 `0.0` |
| `gsm8k_002` | `48` | `48` | `48` | `48` | `1.0` / `1.0` / `1.0` | 6.98 | `"48"` 得 `1.0`，`"50"`、`"40"` 得 `0.0` |

### 3.3 逐路径评分明细

| 题号 | `path_id` | 候选答案 | 状态 (`status`) | `path_score` | Prompt / Completion Tokens | `finish_reason` | `step_labels` |
|---|---|---|---|---:|---|---|---|
| `demo_001` | `0` | `A` | `ok` | `1.0` | 118 / 738 | `stop` | `[[0, 0]]` |
| `demo_001` | `1` | `B` | `ok` | `0.0` | 107 / 525 | `stop` | `[[0, 0]]` |
| `aqua_001` | `0` | `E` | `ok` | `0.0` | 189 / 913 | `stop` | `[[1, 0, 0]]` |
| `aqua_001` | `1` | `E` | `ok` | `0.0` | 192 / 768 | `stop` | `[[0, 0, 0]]` |
| `aqua_001` | `2` | `B` | `ok` | `1.0` | 232 / 1067 | `stop` | `[[0, 0, 0]]` |
| `gsm8k_001` | `0` | `4` | `ok` | `1.0` | 257 / 1132 | `stop` | `[[1, 1, 1, 1, 1]]` |
| `gsm8k_001` | `1` | `5` | `ok` | `0.0` | 213 / 1269 | `stop` | `[[1, 1, 0]]` |
| `gsm8k_001` | `2` | `4` | `ok` | `1.0` | 140 / 1068 | `stop` | `[[1]]` |
| `math_001` | `0` | `7` | `ok` | `1.0` | 156 / 1094 | `stop` | `[[1, 0]]` |
| `math_001` | `1` | `2` | `ok` | `0.0` | 139 / 983 | `stop` | `[[0, 1, 0]]` |
| `math_001` | `2` | `7` | `ok` | `0.0` | 132 / 838 | `stop` | `[[1, 0]]` |
| `svamp_001` | `0` | `15` | `ok` | `1.0` | 162 / 698 | `stop` | `[[1, 1, 1]]` |
| `svamp_001` | `1` | `27` | `ok` | `0.0` | 160 / 849 | `stop` | `[[1, 0]]` |
| `aqua_002` | `0` | `A` | `ok` | `1.0` | 239 / 440 | `stop` | `[[1, 1, 1, 1]]` |
| `aqua_002` | `1` | `B` | `ok` | `0.0` | 190 / 827 | `stop` | `[[1, 0, 0]]` |
| `aqua_002` | `2` | `None` | `ok` | `1.0` | 172 / 1395 | `stop` | `[[1, 1]]` |
| `aqua_002` | `3` | `B` | `empty_reasoning` | `None` | — / — | `None` | `None` |
| `cmath_001` | `0` | `C` | `ok` | `1.0` | 201 / 1107 | `stop` | `[[0, 0]]` |
| `cmath_001` | `1` | `D` | `ok` | `0.0` | 183 / 1114 | `stop` | `[[0, 0, 0]]` |
| `cmath_001` | `2` | `C` | `ok` | `1.0` | 177 / 644 | `stop` | `[[1, 0, 0]]` |
| `gsm8k_002` | `0` | `48` | `ok` | `1.0` | 216 / 725 | `stop` | `[[0, 0, 0, 0]]` |
| `gsm8k_002` | `1` | `50` | `ok` | `0.0` | 144 / 530 | `stop` | `[[1, 0]]` |
| `gsm8k_002` | `2` | `40` | `ok` | `0.0` | 184 / 762 | `stop` | `[[1, 1, 1, 0]]` |

### 3.4 缓存与现象备注
- **缓存复用验证**：切换 `selection.method="best_of_n"` 重测 `demo_001` 时返回 `cache_hit: True`、`answer: "A"`、`selection: "best_of_n"`，未触发模型加载。
- **阶段一 `step_labels` 提示说明**：运行过程中出现 4 次 `No correct/incorrect decisions generated` 警告（对应部分路径思考文本未显式输出字面 `correct`/`incorrect` 标签），但两阶段强制二选一判定仍正常输出了有效 `path_score`。

---

## 4. AQuA 全量验证结果

上游候选已导出为 `self-consistency/exports/sc_test_n10_candidates.jsonl`（2,540 条路径）和 `sc_test_n40_candidates.jsonl`（10,160 条路径），并由 `verifier/results/sc_aqua_test254/` 中的预测与评估文件完整归档。

| 配置 | 候选覆盖率 | Majority | Weighted | Best-of-N | 截断率 |
|---|---:|---:|---:|---:|---:|
| N=10 | 234/254 | 220 | 220 | 218 | 8.07% |
| N=40 | 242/254 | 222 | 222 | 222 | 8.47% |

辩论候选的 v2 评分另存为 `debate_predictions_v2.jsonl` 与 `debate_eval_v2.json`：762 条路径中 81 条截断（10.6%），多数票 216/254；Weighted Voting 未优于多数票。完整复现命令见 [results README](../results/sc_aqua_test254/README.md)。
