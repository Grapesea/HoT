# 结果速览（供 review）

> 数据：AQuA test 254 题。所有数字都可用 `harness/` 下的策略复现，**不需要 GPU**。
> 最后更新：2026-12-07（加入 IRCoT 完整评测与异质集成）

## 1. 主结果

| 策略 | 配置 | 准确率 | token/题 | 备注 |
|---|---|---:|---:|---|
| greedy CoT | `p0_greedy` | 198（77.95%） | 665 | 单路径，2048 token |
| **IRCoT `nor_qa`** | `p6_ircot` | **212（83.46%）** | 未采集 | 单路径；AQuA 无检索语料；245/254 解析成功 |
| 辩论多数投票 | `p4_debate_2048` | 211（83.07%） | 4,459 | 19 题没有多数 |
| SC@10 | `p1_sc_candidates` | 218（85.83%） | 3,834 | 与 SC 模块公布一致 |
| SC@40 | `p1_sc40_candidates` | 222（87.40%） | 16,732 | 最强单一来源 |
| 全量验证 | `p2_verify_real` | 220（86.61%） | 19,248 | 比 SC@40 更贵却更差 |
| **自适应级联** | `p3_cascade_real` | **221（87.01%）** | **8,245** | 约 SC@40 的一半成本 |
| 低置信升级 SC@40 | `p7_budget_cascade` | 221（87.01%） | 9,773 | |
| **辩论 + 验证器裁判** | `p8_debate_referee` | **217（85.43%）** | 4,926 | **+6 题，p=0.031** |
| 辩论 + 全量验证 | `p9_debate_verify_all` | 217（85.43%） | 8,874 | 成本翻倍，无额外收益 |
| SC@10 + IRCoT 集成 | `p10_sc_ircot_ensemble` | 220（86.61%） | 3,834 | 路径级合并 |
| 分歧时升级 IRCoT | `p11_escalate_ircot` | 219（86.22%） | 3,834 | 只调用 43 题 |
| 异质来源集成 | `p12_hetero_ensemble` | **223（87.80%）** | 21,190 | 全场最高，但最贵 |
| **轻量异质集成** | `p13_hetero_light` | **223（87.80%）** | **8,293** | 不需要 PRM |

## 2. 四个结论

**（1）IRCoT 的 AQuA 结果是「无检索对照」，不是检索实验。**
AQuA 没有外部检索语料，模块用 `nor_qa` 四示例入口，单路径拿到 **212/254（83.46%）**，
比 greedy CoT（198）高 14 题，比 SC@10（218）低 6 题。这个差距全部来自**提示格式**，不是检索。
真正的检索增强贡献要看知识密集型数据集：HotpotQA EM 0.300 / F1 0.402、2Wiki 0.254 / 0.334、
MuSiQue 0.044 / 0.092（各 500 题，`ircot_qa` + BM25 top-2 + 2 distractors）。

**（2）ThinkPRM 的重排能力在 AQuA 上接近无效。**
n10 上 weighted = majority = 220；n40 上三种选择策略都是 222。相对 SC@10 多出的 2 题主要来自
「并列不再弃权」，不是验证器的判断力。候选覆盖 92.13%，多数投票已拿到 85.83%，
可修复空间只有 16 题，验证器只兑现了 3 题。

**（3）验证器的真正价值是「置信度」，不是「排序」。**
`max_path_score ≥ 0.9` 的 242 题准确率 89.3%，`< 0.9` 的 12 题只有 33.3%——正好是最难的题。
自适应门控据此把成本压到 SC@40 的 49%，只少 1 题。

**（4）异质来源集成可以在零 PRM 成本下追平级联，并略微超过 SC@40。**
SC / IRCoT / 辩论三种来源的提示与解码都不同，错误相关性低。每个来源各投一票后：

| 组合 | 准确率 | token/题 |
|---|---:|---:|
| SC@10 单独 | 218 | 3,834 |
| SC@40 单独 | 222 | 16,732 |
| **SC@10 + IRCoT + 辩论（等权）** | **223** | **8,293** |
| SC@40 + IRCoT + 辩论（10:2:1） | 223 | 21,190 |

同一份 8,293 token 的预算下，**不用验证器也能拿到 223**，与需要 ThinkPRM 的级联（221 @ 8,245）持平或略好。
注意这 223 里有 6 道平票题回退到上一阶段答案（其中 2 道答对）；严格弃权时为 221。

## 3. 分歧与上限（`python -m harness.tools.analyze_sources`）

| 对比 | 一致率 | 分歧题 | 左边对 | 右边对 |
|---|---:|---:|---:|---:|
| SC@10 vs SC@40 | 96.85% | 8 | 0 | 4 |
| SC@10 vs IRCoT | 88.58% | 29 | 13 | 7 |
| SC@10 vs Debate | 87.01% | 33 | 16 | 9 |
| IRCoT vs Debate | 86.22% | 35 | 12 | 11 |

**Oracle 上限：228/254（89.76%）**——四个来源里至少有一个答对的题数。最好的单一来源是 222，
所以即便有一个完美选择器，也只能再拿 6 题。这说明 AQuA 上「换编排」的收益空间已经接近饱和，
真正的瓶颈是模型本身。

## 4. 复现

```bash
python -m unittest discover -s harness/tests -t .        # 73 项，约 3 秒
python -m harness run --policy harness/configs/p6_ircot.json
python -m harness run --policy harness/configs/p13_hetero_light.json
python -m harness run --policy harness/configs/p3_cascade_real.json
python -m harness run --policy harness/configs/p8_debate_referee.json
python -m harness.tools.analyze_sources
python -m harness compare --a harness/runs/p4_debate_2048 --b harness/runs/p8_debate_referee
```

## 5. 已知限制

- 254 题，1 题 = 0.39 个百分点；除裁判那条（p=0.031）外，其余差距都不显著；
- 阈值 0.9 落在分数的自然空档（0.706 → 0.9999）内，敏感性扫描显示 τ∈(0.71,1.0) 结果一致，不需要 dev 校准；
- 辩论候选的评分在共享 4090 上完成，v2 截断率 10.6%（v1 为 40.5%）；
- IRCoT 的 AQuA 分数是**无检索对照**，不能当作「检索增强有效」的证据；
- IRCoT 没有记录逐题 token，涉及它的策略 `cost_known=false`，成本列只统计了其它来源。

## 6. 目录

- `harness/README.md`：设计文档（架构、契约、策略、门控、局限）
- `harness/TESTING.md`：测试说明
- `harness/configs/`：18 套策略
- `harness/runs/`：各策略的逐题轨迹（gitignore）
- `ircot/results/`：IRCoT 的 AQuA 与三个多跳数据集完整结果
- `verifier/results/sc_aqua_test254/`：ThinkPRM 评分（SC n10/n40 + 辩论 v2）
- `self-consistency/exports/`：SC 候选原文（n10/n40）