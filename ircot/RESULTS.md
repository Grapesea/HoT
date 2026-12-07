# IRCoT 评测结果

## 多跳检索数据集

> 模型：SiliconFlow `Qwen/Qwen3-8B`。系统：`ircot_qa`。固定配置：`prompt_set 1`、`bm25_retrieval_count=2`、`distractor_count=2`。数据：官方 test subsampled 500 题。

| 数据集 | EM | F1 | Precision | Recall | 正确题数 |
|---|---:|---:|---:|---:|---:|
| **HotpotQA** | **0.300** | **0.402** | 0.403 | 0.547 | 150 / 500 |
| **2WikiMultiHopQA** | **0.254** | **0.334** | 0.310 | 0.567 | 127 / 500 |
| **MuSiQue** | **0.044** | **0.092** | — | — | 22 / 500 |

三套 prediction 均覆盖完整 500 题，缺题、空答案和额外题号均为 0。固定 2/2 配置来自上游常用设置；MuSiQue dev 上额外比较了 2/1 和 2/2，后者更好（官方 EM 6.0% vs 3.0%，F1 12.4% vs 10.1%），未继续穷举 12 组超参数。

归档：

- `results/hotpotqa_test500/`：predictions、chains、config、官方指标；预测 SHA-256 `df74c357...3237e3d`。
- `results/2wikimultihopqa_test500/`：predictions、chains、config、普通/官方指标；预测 SHA-256 `c335b0da...35eadf1f`。
- `results/musique_test500/`：predictions、chains、config、普通/官方指标；预测 SHA-256 `1338804c...de85f7`。
- `results/multihop_test_summary.json`：三套数据的官方指标与哈希汇总。
- `results/README.md`：归档目录与复现说明。

运行约束：SiliconFlow 存在 TPM 限制，test 采用 100 题分片；遇到 429 的题使用更长退避重跑，HotpotQA 中 2 道被内容策略拒绝的题使用本地同权 Qwen3-8B 完成，因此没有把失败请求当错误答案计入。

---

# AQuA

> 数据：AQuA test 254 题。模型：SiliconFlow `Qwen/Qwen3-8B`。入口：`nor_qa` 四示例 CoT，`temperature=0`，`max_new_tokens=2048`，关闭 thinking。

## 主结果

| 指标 | 结果 |
|---|---:|
| 正确题数 | **212 / 254** |
| 准确率 | **83.46%** |
| 成功解析选项 | 245 / 254（96.46%） |
| 明确选错 | 33 |
| 无显式最终选项或生成截断 | 9 |
| 缺题 | 0 |
| 并发运行时间 | 554 秒（24 workers） |

与项目内基线相比：

| 方案 | 准确率 | 说明 |
|---|---:|---|
| greedy CoT | 77.95% | 单路径，2048 token 上限 |
| **IRCoT `nor_qa` 对照** | **83.46%** | 单路径，四示例，2048 token 上限 |
| SC@10 | 85.83% | 10 条采样路径投票 |
| SC@40 | 87.40% | 40 条采样路径投票 |

IRCoT 的 AQuA 对照比 greedy 高 14 题，但低于 SC@10。AQuA 没有可检索语料，因此这组结果只衡量 IRCoT 模块在同一四示例提示下的单路径推理质量，不包含多轮检索带来的知识补全。

## 题号与解析

- prediction、ground truth 和 Harness 均覆盖 `aqua-test-000000` 至 `aqua-test-000253`，缺题为 0。
- 答案解析只接受显式 `answer/choice/option`、Markdown 粗体选项、`\boxed{(A)}` 和独立 A–E；不会从正文算术结果反推选项。
- 9 道未解析题均为模型在 2048 token 内没有给出最终选项或明确表示“不在选项中”，没有人工补答案。
- 模块自带 `evaluate.py`、独立 `evaluate_aqua.py` 和 Harness `p6_ircot` 均得到 212/254。

## 复现

```bash
cd ircot
python runner.py nor_qa qwen3-8b aqua write --prompt_set 1
python runner.py nor_qa qwen3-8b aqua predict --prompt_set 1 --eval_test --threads 24
python evaluate_aqua.py \
  predictions/nor_qa_qwen3_8b_aqua____prompt_set_1/prediction__aqua_to_aqua__test_subsampled.json \
  --output results/aqua_test254/eval.json

cd ..
python -m harness run --policy harness/configs/p6_ircot.json
```

离线复核已归档预测：

```bash
python ircot/evaluate_aqua.py \
  ircot/results/aqua_test254/predictions.json \
  --ground-truth ircot/processed_data/aqua/test_subsampled.jsonl

python -m harness run --policy harness/configs/p6_ircot.json
```

## 归档文件

- `results/aqua_test254/predictions.json`：254 题最终答案字段。
- `results/aqua_test254/chains.txt`：254 题完整可打印推理链。
- `results/aqua_test254/eval.json`：准确率、解析覆盖、混淆矩阵、错误题号和输入哈希。
- `results/aqua_test254/module_metrics.json`：IRCoT 自带评估器输出，严格选项 EM 同为 0.834645669。
- `results/aqua_test254/config.jsonnet`：实际实例化配置。
- `results/aqua_test254/run_metadata.json`：模型、参数、并发数、运行时间、命令和 SHA-256。

## 已知限制

1. AQuA 无检索语料，`nor_qa` 不是 IRCoT 论文中的 HotpotQA 多轮检索设置。
2. SiliconFlow 生成器当前未回传 token usage，因此这组实验只报告准确率和耗时，token 成本记为未知。
3. 9 道解析失败题可能与 2048 token 上限有关；没有为追求分数而提高上限或人工挑选答案。
4. 多跳 test 使用固定 2/2 配置，没有穷举全部 12 组超参数；MuSiQue 只比较了 2/1 与 2/2。
5. SiliconFlow 的 TPM 与内容策略会中断长批次，因此多跳结果采用分片、重试和少量本地 Qwen3 补跑。
