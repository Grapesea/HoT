# 测试指南

一句话：**Harness 73 个测试；IRCoT 11 个测试；均不需要 GPU**。

```bash
python -m unittest discover -s harness/tests -t .
```

（从仓库根目录执行。`-t .` 是为了让 `harness` 能被当作包导入。）

IRCoT 自身的转换、答案归一化、SiliconFlow 请求和评测脚本测试从 `ircot/` 目录运行：

```bash
cd ircot
python -m unittest discover -s tests -v
```

---

## 1. 测试分七层，各证明一件事

| 层 | 文件 | 证明什么 | 数量 |
|---|---|---|---:|
| **契约** | `test_contracts.py` | harness 的数据形状与 verifier 模块一致；投票/并列/多数规则正确 | 9 |
| **数据** | `test_baselines.test_dataset_alignment` | 254 题的行号、选项、答案与 SC 存档对齐（第 163 题 gold=D） | 1 |
| **接线** | `test_verifier_wiring.py`、`test_debate_protocol.py`、`test_retrieval_slot.py`、`test_ircot_plugin.py` | 四个模块**真的**插上了，不是"长得像" | 19 |
| **编排行为** | `test_runner.py`、`test_policy.py` | 门控会跳过、失败会回退、断点续跑不重复、非法门控会被拒 | 10 |
| **集成与投票** | `test_vote.py`、`test_debate_referee.py` | 路径级/来源级两种语义、平票规则、裁判只在该介入时介入 | 9 |
| **端到端复现** | `test_baselines.py` | 回放存档后，各基线与原模块公布的数字逐一相等，token 也能对上 | 10 |
| **真实产物回放** | `test_replay_sources.py`、`test_real_predictions.py`、`test_verifier_input_export.py` | 候选原文、真实 predictions、外部插件都能正确加载与映射 | 14 |

回归断言里最硬的几条：

| 策略 | 期望 | 依据 |
|---|---:|---|
| `p0_greedy` | 198 | SC 模块公布 77.95% |
| `p1_sc10` / `p1_sc_candidates` | 218 | SC 模块 85.83%，两条路径互证 |
| `p1_sc40` / `p1_sc40_candidates` | 222 | 87.40%，逐题与存档一致 |
| `p6_ircot` | 212 | IRCoT `evaluate_aqua.py` 的 212 |
| `p4_debate_1024` / `p4_debate_2048` | 207 / 211 | debate 模块 README |
| `p3_cascade_real` / `p7_budget_cascade` | 221 | 真实 ThinkPRM 分数 |
| `p8_debate_referee` | 217 | 辩论多数 211 + 裁判净 +6 |
| `p12` / `p13` 异质集成 | 223 | 三来源投票 |

最后一个是最硬的：`assertEqual(summary["correct"], 218)` 这种断言，任何人改坏了立刻红。

---

## 2. 「三个模块接上了吗」——逐模块的判据

### Self-Consistency

| 判据 | 证据 |
|---|---|
| 提示词与解析复用他们的实现 | `plugins/self_consistency.py` 直接 `import self_consistency.generate.make_prompt` 和 `parser.TargetChoiceParser`，没有另写一份 |
| 结果可对齐 | `test_sc10` → 218、`test_sc40` → 222，与 `runs/paper_aqua_test254_seed42/summary.json` 完全一致 |
| 数据行号对齐 | `test_dataset_alignment`（第 163 题 gold=D，正是存档里 index=163 的那题） |

### Verifier

这是最容易"看起来接上了、其实没接上"的一个，所以单独写了 4 个测试：

| 判据 | 测试 | 做法 |
|---|---|---|
| 能导入真实的包（且不加载权重） | `test_field_mapping` | `_load_verifier_class()` → 真的 `verifier.Verifier` |
| 字段映射正确 | `test_field_mapping` | 注入 `FixedAdapter`（用他们公开的 `adapter=` 注入点和 `VerificationResult`），断言 `answer`/`margin`/`max_path_score`/`tokens` |
| `no_valid_path` 语义 | `test_invalid_scores_become_no_valid_path` | 所有分数非法 → `ok=False`、`status="no_valid_path"`、`answer=None` |
| 没有权重时能降级 | `test_missing_adapter_degrades_instead_of_crashing` | 不注入 adapter → 他们抛 `RuntimeError` → Runner 捕获为 `status="error"`，保留上一阶段答案并记 `fallbacks` |
| **能改判** | `test_verifier_can_override_debate_answer` | 第 67 题辩论多数是 A（gold 是 B），给 B 高分 → 最终答案变 B，`source="verify"` |

最后一条是端到端的：`debate` 阶段真的读了存档、`verifier` 阶段真的调了他们的 `verify()`。

### Multi-Agent Debate

| 判据 | 测试 | 做法 |
|---|---|---|
| 协议常量一致 | `test_parse_final_*`、`test_excerpt_bounds` | `FINAL: X` 解析、`**FINAL: A**`、540 字节摘录 |
| 投票规则一致 | `test_archive_agrees_with_stored_votes` | 拿存档里 `first_vote`/`final_vote` 反查我们的多数规则（12 题 × 2 轮） |
| 结果可对齐 | `test_debate_1024` / `test_debate_2048` | 207 / 211，与 README 一致 |

### 第 4 个模块（IRCoT）

| 判据 | 测试 |
|---|---|
| 通用检索插槽可空跑 | `test_retrieval_slot.py` |
| IRCoT `{qid: 文本}` prediction 能解析 | `test_ircot_plugin.py`（6 项） |
| 固定完整 prediction 可端到端回放 | `p6_ircot` + `ircot/results/aqua_test254/eval.json` |

### 真实产物（组员交付后）

| 判据 | 测试 / 命令 |
|---|---|
| 候选原文能加载、能投票、能算 token | `test_replay_sources.CandidateSource`（2 项） |
| predictions 的分数能贴回路径、token 能用 | `test_replay_sources.PredictionSource`（3 项） |
| 两份产物串起来能改判、能回退 | `test_replay_sources.EndToEnd`（1 项） |
| 外部插件能按目录加载 | `test_replay_sources.ExternalPlugin`（3 项） |
| IRCoT 的 AQuA 转换、答案解析与独立评测 | `ircot/tests/`（11 项） |
| **导出本身是否正确** | `python -m harness run --policy harness/configs/p1_sc_candidates.json`，`correct` 必须等于 218（**已通过**：218 / 222 均与存档逐题一致） |

---

## 3. 怎么单独跑一个测试

```bash
# 整个文件
python -m unittest harness.tests.test_verifier_wiring -v

# 单个用例
python -m unittest harness.tests.test_baselines.BaselineReproduction.test_sc10 -v
```

失败了怎么看：

- `FAIL` = 断言不成立，通常是**数字变了**（数据集被改、顺序变了、解析规则改了）；
- `ERROR` = 抛异常，通常是**导入或环境问题**（路径、缺文件）。

---

## 4. 手工冒烟：5 条命令，看输出对不对

```bash
# 1) 策略能被解析
python -m harness policies
# 期望：列出 8 个策略，最后一行是 p5_retrieval_slot

# 2) 单题轨迹：高共识题应当跳过验证
python -m harness demo --policy harness/configs/p3_cascade.json --question 17
# 期望：sc10 答案 D、top1_share=1.00，verify/debate/judge 都是 skipped

# 3) 单题轨迹：分歧题应当触发验证并记录回退
python -m harness demo --policy harness/configs/p3_cascade.json --question 114
# 期望：sc10 counts={D:6,E:4} → verify no_valid_path → debate → judge，末尾有「回退记录」

# 4) 小批量跑 + 断点续跑
python -m harness run --policy harness/configs/p1_sc10.json --limit 5 --out harness/runs/_smoke
python -m harness run --policy harness/configs/p1_sc10.json --limit 5 --out harness/runs/_smoke
# 期望：第二次不重跑任何题，traces.jsonl 仍是 5 行
# （summary 里的 questions 是累计题数，所以两次都是 5，不是 bug）

# 5) 配对比较
python -m harness compare --a harness/runs/p1_sc40 --b harness/runs/p3_cascade
# 期望：输出 delta_accuracy、a_only/b_only、p_value
```

跑完 `harness/runs/_smoke/` 可以直接删掉（在 .gitignore 里，不影响提交）。

---

## 5. 需要目标机器复核的部分

1. **ThinkPRM live**：在目标 GPU 上跑 `p2_verify.json --limit 1`，检查 `path_scores`、`token_usage` 和显存余量；全量回放结果已归档。
2. **SC live 与存档一致性**：同一 prompt、`n=10`、`T=0.7` 重采样，比较答案分布；采样随机性应与存档一致。
3. **Debate live 与存档一致性**：复用现有角色提示，跑 1 题并核对提示拼接与 `FINAL: X` 解析。
4. **IRCoT 检索数据集**：AQuA 的 `nor_qa` 结果已完整评测；HotpotQA/2Wiki/MuSiQue 仍需 Elasticsearch 语料和检索索引。

共同判断标准：**同样的输入，Harness 输出必须能与原模块单独运行的结果对上**。

---

## 6. 常见失败对照

| 现象 | 原因 | 处理 |
|---|---|---|
| `ModuleNotFoundError: No module named 'verifier'` | 走的是 mock 分支，却想用 library；或 `verifier/` 目录丢了 | `Kind` 改回 `mock`，或确认 `verifier/verifier/__init__.py` 存在 |
| `ImportError: 导入到的是 verifier 命名空间目录` | `sys.path` 顺序问题（拿到的是没有 `__init__.py` 的外层目录） | 检查是否同时把仓库根目录加进了 `sys.path` |
| `AssertionError: 217 != 218` | 数据集或解析规则被改动 | `git status` 看 `self-consistency/` 是否被动过 |
| 中文输出乱码 | Windows 控制台编码 | `$env:PYTHONIOENCODING='utf-8'` |
| 测试卡在临时目录 `PermissionError` | 沙箱不允许删系统 TEMP | 测试已改用 `harness/runs/_tests/`，若仍报错说明用了系统 TEMP |
