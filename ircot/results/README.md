# IRCoT 评测归档

本目录保存可直接复核的固定预测、推理链、配置和官方指标。

## AQuA

- `aqua_test254/`：`nor_qa` 无检索对照，212/254（83.46%）。

## 多跳检索

固定配置：`ircot_qa`、`prompt_set 1`、`bm25_retrieval_count=2`、`distractor_count=2`。

| 数据集 | 题数 | EM | F1 | 目录 |
|---|---:|---:|---:|---|
| HotpotQA | 500 | 0.300 | 0.402 | `hotpotqa_test500/` |
| 2WikiMultiHopQA | 500 | 0.254 | 0.334 | `2wikimultihopqa_test500/` |
| MuSiQue | 500 | 0.044 | 0.092 | `musique_test500/` |

汇总指标与预测哈希保存在 `multihop_test_summary.json`。所有目录均包含：

- `predictions.json`：按官方 test 文件顺序排列的最终答案；
- `chains.txt`：逐题检索与生成链；
- `config.jsonnet`：实际配置；
- `metrics.json`：模块内置指标（HotpotQA 因上游 support 断言异常未生成）；
- `official_metrics.json`：官方答案 EM/F1/Precision/Recall。

完整说明、运行限制和 AQuA 结果见上级 [RESULTS.md](../RESULTS.md)。
