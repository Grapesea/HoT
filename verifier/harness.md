# Harness 与多模块协同编排：设计到落地

本文档汇总了在接入 Verifier 插件后，可在 **Agent Harness** 与 **Multiagent Debate** 层面落地的编排策略。这些机制不属于 Verifier 模块内部职责，但能充分复用 Verifier 的评分与置信度输出，显著提升整个系统的准确率-开销权衡（Accuracy-Cost Trade-off）以及大作业 Bonus（Harness Engineering）的完成度。

调用方应先检查返回状态：`status="no_valid_path"` 表示没有可选路径，`answer=None`。Harness 会保留上一阶段答案并记录 `fallbacks`，不会把它当作正常 Verifier 答案。主实验采用单次验证，评分失败不自动重试，逐路径失败原因保存在 `path_scores` 中。

| 编排机制 | 当前状态 | 结果 |
|---|---|---|
| 分歧触发验证 | 已实现 | `p3_cascade_real`：SC@10 后只对低置信题升级，221/254，8,245 token/题 |
| 低置信度升级 | 已实现 | `p7_budget_cascade`：低置信题补采到 SC@40，221/254 |
| Debate referee | 已实现 | `p8_debate_referee`：19 道无多数题中 +6 对、-3 错，净 +6，McNemar `p=0.031` |
| 失败回退 | 已实现 | `no_valid_path` 保留上一阶段答案，并写入逐题 trace |

---

## 1. 分歧触发验证（Disagreement-Triggered / Adaptive Verification）

### 动机
在 Self-Consistency 采样 $N$ 条路径后，对每道题都全量调用 7B 规模的 Verifier 会带来较高的推理延迟。对于简单题目，多数投票本身已经高度一致，此时调用 Verifier 几乎没有增益。

### Harness 编排逻辑
在 Self-Consistency 完成采样后、调用 Verifier 之前，由 Harness 计算候选答案的票数分布：

1. **高共识跳过**：若第一名答案的得票占比超过设定阈值（例如 $\ge 80\%$），Harness 直接采纳该答案，跳过 Verifier 调用。
2. **分歧唤醒**：仅当候选答案存在明显分歧（如最高得票占比 $< 80\%$，或答案分布熵高于阈值）时，才将候选路径送入 Verifier 进行重排。
3. **局部剪枝（可选）**：在唤醒 Verifier 时，Harness 也可仅筛选得票前两名的候选答案所对应的路径送入验证，进一步压缩验证开销。

### 实测价值

真实 ThinkPRM 评分下，`max_path_score < 0.9` 只命中 12 道题，其准确率为 33.3%；高分组为 89.3%。自适应级联利用这个信号，把成本压到 SC@40 的约 49%，只少答对 1 题。

---

## 2. 基于置信度的低置信度升级（Low-Confidence Escalation）

### 动机
即便经过 Verifier 重排，部分极难题目仍可能出现多个候选答案得分接近、或所有路径质量都偏低的情况。此时单靠静态采样已难以解决，适合升级到更高开销的推理插件（如 Multiagent Debate 或 IRCoT）。

### 接口依赖
Verifier 在 `verify()` 返回结果中已提供标准化的 `confidence` 字段：

```python
"confidence": {
    "top1_share": 0.8293,      # 第一名答案票权占比
    "margin": 0.6586,          # 第一名与第二名答案的票权差
    "max_path_score": 0.884352 # 所有候选路径中的最高分
}
```

### Harness 编排逻辑
1. 先执行轻量级流水线：`Self-Consistency -> Verifier`。
2. Harness 检查 `result["confidence"]`：
   - 若 `margin >= threshold_margin` 且 `max_path_score >= threshold_score`，直接输出 `result["answer"]`。
   - 否则判定为**低置信度难例**，由 Harness 自动将其路由至 **Multiagent Debate** 模块（甚至可将 Verifier 选出的前两条高分但答案不同的路径作为 Debate 的初始立场），进行多轮反思与辩论。

### 实测价值

Harness 已支持 `sc10 → verify → sc40` 的预算级联。它证明“先低成本采样，再按验证置信度补算力”在当前数据上可行，但相对 SC@40 的差异不显著，报告中应如实标注。

---

## 3. 多智能体辩论的裁判机制（Debate Referee）

### 动机
在 Multiagent Debate 中，多个 Agent 经过预设轮次（如 3 轮）讨论后，经常仍无法达成完全一致。传统做法只能随机选一个 Agent 或再做一次简单多数投票。

### Harness / Debate 编排逻辑
当 Debate 达到最大轮次仍未收敛时：

1. 将最后一轮各 Agent 的完整推理过程与最终答案，按标准 `paths` 格式封装。
2. 调用 Verifier 的 `verify(question, paths)` 接口，由 Verifier 充当客观裁判（Referee），根据过程或结果评分给出最终拍板答案。

### 实测价值

无需修改 Debate 内部提示词或 Verifier 代码，Harness 已完成裁判接入：辩论多数票从 211/254 提升到 217/254，且裁判没有把任何原本正确的多数票改错。
