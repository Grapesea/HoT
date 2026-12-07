# AQuA Test 254 · IRCoT 归档

本目录固定 IRCoT `nor_qa` 在 AQuA test 上的完整预测与评估证据。

| 文件 | 内容 |
|---|---|
| `predictions.json` | 254 题最终预测字段，SHA-256 `82e37499260456337d842b1cb32b4259f3d12ed024bc0627e93875adf14e09c1` |
| `chains.txt` | 254 题原始推理链，SHA-256 `155043f615bf6695e5d34fc690eda576a7b7f9791df296d4983a871f07d51df9` |
| `config.jsonnet` | 实际运行配置 |
| `eval.json` | 独立评测报告：212/254，解析覆盖 245/254 |
| `module_metrics.json` | IRCoT 自带 `evaluate.py` 的严格选项指标 |
| `run_metadata.json` | 命令、模型参数、并发、耗时和输入/产物哈希 |

离线复算：

```bash
python ircot/evaluate_aqua.py \
  ircot/results/aqua_test254/predictions.json \
  --ground-truth ircot/processed_data/aqua/test_subsampled.jsonl
```

Harness 回放：

```bash
python -m harness run --policy harness/configs/p6_ircot.json
```

口径说明与限制见上级 [RESULTS.md](../../RESULTS.md)。
