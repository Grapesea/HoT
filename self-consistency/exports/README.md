# AQuA 测试集的 Self-Consistency 候选

> 状态：已验收。兼容 Harness `p1_sc_candidates/p1_sc40_candidates` 与 Verifier 离线批量评测；原始生成文件和导出脚本哈希均已固定。

Harness 和 verifier 可以直接读取本目录的 UTF-8 JSONL 文件。每行一道题，按 AQuA 测试集的零基行号排列。用 `id` 连接候选与标签，两种采样规模共用 `sc_test_n10_labels.jsonl`。推理时只读取 candidates，评估时再读取 labels。

| 文件 | 行数 | 路径总数 | 字节数 |
| --- | ---: | ---: | ---: |
| `sc_test_n10_candidates.jsonl` | 254 | 2,540 | 3,051,778 |
| `sc_test_n10_labels.jsonl` | 254 | — | 9,398 |
| `sc_test_n40_candidates.jsonl` | 254 | 10,160 | 12,721,177 |

N=10 的候选与标签共 3,061,176 字节。三个 JSONL 文件共 15,782,353 字节。

每题保留前 N 条采样，顺序为 `sample=0..N-1`，排除 greedy 记录。每条路径的 `reasoning`、`output_tokens` 分别取自原始记录的 `text`、`output_tokens`。导出器用同一题的存档 prompt 构造 `TargetChoiceParser`，传入原文及 `finish_reason` 得到答案。解析失败记为 `null`，投票时跳过；最高票并列或没有有效票时弃权。

## 重新生成

在 `self-consistency/` 下执行。需要把下表两个原始 JSONL 分片放入 `runs/paper_aqua_test254_seed42/`。仅使用 Python 标准库和仓库中的解析、投票代码。

```sh
python -m self_consistency.export_candidates --run runs/paper_aqua_test254_seed42 --n 10 --out exports/
python -m self_consistency.export_candidates --run runs/paper_aqua_test254_seed42 --n 40 --out exports/
```

第二条命令也会生成 `sc_test_n40_labels.jsonl`，内容与 N=10 标签逐字节一致，仓库中只保留一份。

| 运行目录中的源文件 | SHA-256 |
| --- | --- |
| `paths_gpu4.jsonl` | `e78bdc9d14d1f8e6496048f8a7c3bf027d1bad136a7a7cb6f20b3923295cc539` |
| `paths_gpu5.jsonl` | `b13f727b4b5899a4b259ba5de8ec440b869e380b4466e24558b028365523024a` |
| `config.json` | `eaf76d3dd35e3439d2f479d2c77766d168ce18031f16fbdc9900ba8b5de112eb` |

## 验收结果

两份候选和标签的 ID 都恰好覆盖 `aqua_test_0000` 至 `aqua_test_0253`，重复题、缺题、重复采样和缺失采样均为 0。每题均有 A–E 五个选项，所有推理原文均非空。对每条路径核对解析答案，对每题核对 `summary.json` 中对应采样规模的票数、最终选项与并列状态。

| 采样规模 | 解析失败路径 | 与存档投票一致 | 多数票答对 |
| --- | ---: | ---: | ---: |
| N=10 | 206 / 2,540 | 254 / 254 | 218 / 254 |
| N=40 | 864 / 10,160 | 254 / 254 | 222 / 254 |
