# 结果速览（供 review）

> 数据：AQuA test 254 题。所有数字都可用 `harness/` 下的策略复现，不需要 GPU。
> 最后更新：2026-12-06

## 1. 主结果

| 策略 | 配置 | 准确率 | token/题 | 备注 |
|---|---|---:|---:|---|
| greedy CoT | `p0_greedy` | 198（77.95%） | 665 | 单路径基线 |
| IRCoT `nor_qa` 对照 | `p6_ircot` | 212（83.46%） | 未采集 | AQuA 无检索语料；245/254 解析成功 |
| SC@10 | `p1_sc_candidates` | 218（85.83%） | 3,834 | 与 SC 模块公布一致 |
| SC@40 | `p1_sc40_candidates` | 222（87.40%） | 16,732 | 当前最强基线 |
| 全量验证 | `p2_verify_real` | 220（86.61%） | 19,248 | 比 SC@40 更贵却更差 |
| **自适应级联** | `p3_cascade_real` | **221（87.01%）** | **8,245** | 约 SC@40 的一半成本 |
| 辩论多数投票 | `p4_debate_2048` | 211（83.07%） | 4,459 | 19 题没有多数 |
| **辩论 + 验证器裁判** | `p8_debate_referee` | **217（85.43%）** | 4,926 | **+6 题，p=0.031** |
| 辩论 + 全量验证 | `p9_debate_verify_all` | 217（85.43%） | 8,874 | 成本接近翻倍，无额外收益 |

## 2. 三个结论

**（1）ThinkPRM 的重排能力在 AQuA 上接近无效。**
n10 上 weighted = majority = 220；n40 上三种选择策略都是 222。相对 SC@10 多出的 2 题主要来自「并列不再弃权」，
不是验证器的判断力。候选覆盖 92.13%，多数投票已拿到 85.83%，可修复空间只有 16 题，验证器只兑现了 3 题。

**（2）验证器的真正价值是「置信度」，不是「排序」。**
`max_path_score ≥ 0.9` 的 242 题准确率 89.3%，`< 0.9` 的 12 题只有 33.3%——正好是最难的题。
自适应门控据此把成本压到 SC@40 的 49%，只少 1 题。

**（3）唯一的显著协同：辩论 + 验证器裁判。**
辩论有 19 题吵不出多数，裁判介入后答对 6 题、答错 3 题，且**从未把原本正确的多数票改错**。
+6 题，McNemar `p = 0.031`；成本只增加约 400 token/题（+9%）。
两批评分（截断率 40.5% / 10.6%）结论完全一致。

## 3. 复现

```bash
python -m unittest discover -s harness/tests -t .        # 62 项，约 3 秒
python -m harness run --policy harness/configs/p3_cascade_real.json
python -m harness run --policy harness/configs/p8_debate_referee.json
python -m harness run --policy harness/configs/p6_ircot.json
python -m harness compare --a harness/runs/p4_debate_2048 --b harness/runs/p8_debate_referee
```

## 4. 已知限制

- 254 题，1 题 = 0.39 个百分点；除裁判那条外，其余差距都不显著；
- 阈值 0.9 落在分数的自然空档（0.706 → 0.9999）内，敏感性扫描显示 τ∈(0.71,1.0) 结果一致，不需要 dev 校准；
- 辩论候选的评分在共享 4090 上完成，v2 截断率 10.6%（v1 为 40.5%）；
- 辩论候选还没有 verifier 同学在 A10 上复跑的一版（可选）。
- IRCoT 的 AQuA 结果是 `nor_qa` 无检索对照，不能替代 HotpotQA/2Wiki/MuSiQue 上的多轮检索评测。

## 5. 目录

- `harness/README.md`：设计文档（架构、契约、策略、门控、局限）
- `harness/TESTING.md`：测试说明
- `harness/configs/`：16 套策略
- `harness/runs/`：各策略的逐题轨迹（gitignore）
- `verifier/results/sc_aqua_test254/`：ThinkPRM 评分（SC n10/n40 + 辩论 v2）
- `self-consistency/exports/`：SC 候选原文（n10/n40）
