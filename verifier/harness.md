# Harness 与多模块协同编排建议（面向 Harness / Debate 同学）

本文档汇总了在接入 Verifier 插件后，可在 **Agent Harness** 与 **Multiagent Debate** 层面落地的编排策略。这些机制不属于 Verifier 模块内部职责，但能充分复用 Verifier 的评分与置信度输出，显著提升整个系统的准确率-开销权衡（Accuracy-Cost Trade-off）以及大作业 Bonus（Harness Engineering）的完成度。

调用方应先检查返回状态：`status="no_valid_path"` 表示没有可选路径，`answer=None`。此时 Harness 应使用已经生成的 Self-Consistency 答案并记录回退，再结束本轮选择；不要把它当作正常 Verifier 答案。主实验采用单次验证，评分失败不自动重试，逐路径失败原因保存在 `path_scores` 中。以下为编排建议，当前仓库尚未实现 Harness 回退代码。

---

## 1. 分歧触发验证（Disagreement-Triggered / Adaptive Verification）

### 动机
在 Self-Consistency 采样 $N$ 条路径后，对每道题都全量调用 7B 规模的 Verifier 会带来较高的推理延迟。对于简单题目，多数投票本身已经高度一致，此时调用 Verifier 几乎没有增益。

### Harness 编排逻辑
在 Self-Consistency 完成采样后、调用 Verifier 之前，由 Harness 计算候选答案的票数分布：

1. **高共识跳过**：若第一名答案的得票占比超过设定阈值（例如 $\ge 80\%$），Harness 直接采纳该答案，跳过 Verifier 调用。
2. **分歧唤醒**：仅当候选答案存在明显分歧（如最高得票占比 $< 80\%$，或答案分布熵高于阈值）时，才将候选路径送入 Verifier 进行重排。
3. **局部剪枝（可选）**：在唤醒 Verifier 时，Harness 也可仅筛选得票前两名的候选答案所对应的路径送入验证，进一步压缩验证开销。

### 预期价值
可在实验报告中绘制“准确率 vs. 验证耗时/调用率”的帕累托曲线，直观展示自适应编排带来的效率收益。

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

### 预期价值
实现了从“单模块独立运行”到“置信度驱动的多插件动态路由”的跨越，是非常典型的 Agentic Harness Engineering 实践。

---

## 3. 多智能体辩论的裁判机制（Debate Referee）

### 动机
在 Multiagent Debate 中，多个 Agent 经过预设轮次（如 3 轮）讨论后，经常仍无法达成完全一致。传统做法只能随机选一个 Agent 或再做一次简单多数投票。

### Harness / Debate 编排逻辑
当 Debate 达到最大轮次仍未收敛时：

1. 将最后一轮各 Agent 的完整推理过程与最终答案，按标准 `paths` 格式封装。
2. 调用 Verifier 的 `verify(question, paths)` 接口，由 Verifier 充当客观裁判（Referee），根据过程或结果评分给出最终拍板答案。

### 预期价值
无需修改 Debate 内部提示词或 Verifier 代码，仅通过 Harness 胶水层即可完成两个独立模块的深度协同。
