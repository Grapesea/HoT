# HoT 推理模块结构说明

本文说明 HoT 仓库中“推理模块”的代码结构、调用关系和数据流。这里的“推理模块”既包括 Self-Consistency、Verifier、Multi-Agent Debate、IRCoT 等算法模块，也包括 Harness 如何把模型调用、路径、检索上下文、门控、预算和最终答案组织成一次可复现实验。

本文以当前代码为准，主要依据：

- [contracts.py](contracts.py)：统一数据契约
- [policy.py](policy.py)：策略、门控和预算声明
- [runner.py](runner.py)：逐题执行与回退
- [plugins/](plugins/)：算法插件和适配器
- [trace.py](trace.py)、[eval.py](eval.py)：轨迹留档与评测
- [../self-consistency/](../self-consistency/)、[../verifier/verifier/](../verifier/verifier/)、[../Multi-Agent-Debate/](../Multi-Agent-Debate/)、[../ircot/](../ircot/)：各算法模块的真实实现

## 1. 总体结构

HoT 采用“控制面 + 算法面”的分层结构。Harness 是控制面，负责阶段顺序、门控、预算、回退和留档；四个算法模块负责生成候选路径、给路径评分、执行辩论或交错检索。

```mermaid
flowchart LR
    Q["Question<br/>题干 + 选项"] --> P["Policy<br/>steps / gates / budget"]
    P --> R["Runner<br/>逐题调度"]
    R --> PL["Plugin.run()<br/>统一插件接口"]
    PL --> A["Agent"]
    PL --> S["Self-Consistency"]
    PL --> V["Verifier / ThinkPRM"]
    PL --> D["Multi-Agent Debate"]
    PL --> I["IRCoT"]
    PL --> G["Vote / Ensemble"]
    A --> O["StageOutcome<br/>paths / answer / confidence / cost"]
    S --> O
    V --> O
    D --> O
    I --> O
    G --> O
    O --> T["Runner State<br/>paths / context / metrics"]
    T --> R
    T --> H["HarnessResult"]
    H --> X["traces.jsonl<br/>summary.json<br/>manifest.json"]
```

关键设计点：

1. **统一契约**：所有算法都返回 `StageOutcome`，Runner 不依赖某个算法的内部类。
2. **声明式策略**：阶段顺序、触发条件、调用上限和 token 上限写在 JSON policy 中。
3. **在线与回放等价**：同一插件可以读取真实模型结果、归档候选或在线调用模型，上层流程保持不变。
4. **失败不终止整批**：插件异常会被 Runner 转成 `status="error"` 的阶段结果，保留前一阶段答案继续运行。
5. **可审计**：每条路径、每阶段成本、门控跳过原因和回退事件都会写入轨迹。

## 2. 目录与职责

### 2.1 Harness 控制面

| 文件 | 职责 |
|---|---|
| [`contracts.py`](contracts.py) | 定义 `Question`、`Path`、`StageOutcome`、`HarnessResult`，以及 SC 投票和辩论多数规则 |
| [`policy.py`](policy.py) | 读取 policy JSON，校验插件和门控，解释指标阈值 |
| [`runner.py`](runner.py) | 逐题执行 `steps`，注入上下文与候选路径，处理预算、门控、异常和最终回退 |
| [`backends/__init__.py`](backends/__init__.py) | OpenAI 兼容后端、环境变量展开和重试 |
| [`plugins/__init__.py`](plugins/__init__.py) | 插件注册表和外部插件加载入口 |
| [`trace.py`](trace.py) | 写入 `traces.jsonl`、`summary.json` 和实验 manifest |
| [`eval.py`](eval.py) | 汇总准确率、来源、阶段归因、成本和 McNemar 检验 |
| [`cli.py`](cli.py) | `run`、`demo`、`agent`、`ui`、`eval`、`compare`、`policies` 命令 |
| [`ui.py`](ui.py) | 终端交互路由，覆盖在线推理和 AQuA 回放 |

### 2.2 算法模块

| 目录 | 核心入口 | 作用 |
|---|---|---|
| `self-consistency/self_consistency/` | `generate.py`、`parser.py`、`score.py` | Qwen3-8B 多路径采样、AQuA 选项解析、多数投票和候选导出 |
| `verifier/verifier/` | `core.py`、`runtime.py`、`__main__.py` | ThinkPRM 推理切分、路径评分、聚合、答案选择和批量 CLI |
| `Multi-Agent-Debate/` | `run_test_both.py`、`summarize.py` | 三角色、两轮辩论、逐题存档和结果复核 |
| `ircot/commaqa/` | `inference/ircot.py`、`inference/model_search.py` | 检索、推理、退出判断组成的状态图执行器 |
| `harness/plugins/` | 各类 `*.py` 插件 | 把独立算法包适配成统一 `Plugin.run()` |

## 3. 统一数据契约

### 3.1 `Question`

`Question` 是一道题的只读输入：

```python
Question(
    id="aqua_test_0114",
    text="...",
    options={"A": "...", "B": "...", "C": "...", "D": "...", "E": "..."},
    gold="D",
    meta={"row": 114},
)
```

- `options` 已经统一为 `dict[str, str]`，避免 AQuA 原始 `["A) ..."]` 和 Verifier 期望格式不一致。
- `gold` 只用于评测，不会进入模型提示词或 Verifier 输入。
- `row` 用于把数据集行号与 SC、Debate、IRCoT 的归档结果对齐。

### 3.2 `Path`

`Path` 表示一条候选推理路径：

```python
Path(
    path_id="sc_03",
    reasoning="完整推理原文",
    answer="D",
    prompt_id="sc_4shot_t14",
    stage="sc10",
    meta={"tokens": 812, "path_score": 0.99},
)
```

- `reasoning` 是 Verifier 的输入核心。只有答案、没有推理原文的归档路径不能真实评分。
- `answer` 是规范化后的选项字母或开放题答案，解析失败时为 `None`。
- `prompt_id` 标记提示协议，防止把不同提示来源的结果误认为同一来源。
- `meta.path_score` 在 Verifier 评分后回填。
- 轨迹只保存 `summary()`，即答案、分数、字符数和 token，不默认写入全部推理原文。

### 3.3 `StageOutcome`

`StageOutcome` 是插件之间唯一的结果协议：

```python
StageOutcome(
    stage="verify",
    kind="scorer",
    ok=True,
    status="ok",
    paths=[...],
    answer="D",
    confidence={"top1_share": 0.91, "margin": 0.72, "max_path_score": 0.99},
    tokens={"prompt": 1000, "completion": 200, "total": 1200},
    calls=10,
    errors=[],
    extra={"selection_method": "weighted_voting"},
    cost_known=True,
)
```

常用字段语义：

| 字段 | 语义 |
|---|---|
| `kind` | `reasoner`、`scorer`、`debater`、`retriever`、`aggregator` |
| `ok` | 阶段是否正常完成。`ok=True` 不代表一定有 `answer`，例如辩论可能没有多数 |
| `status` | `ok`、`no_valid_path`、`invalid_score`、`error`、`skipped` 等 |
| `confidence` | 门控使用的指标，例如 `top1_share`、`margin`、`max_path_score` |
| `tokens` | 阶段成本。有 `total` 时直接使用，否则累加 prompt 和 completion |
| `cost_known` | 回放或 mock 没有完整成本时必须设为 `False` |
| `extra` | 阶段特有信息，例如检索片段、评分方法、来源文件 |

### 3.4 `HarnessResult`

`HarnessResult` 是一道题的最终结果，包含：

- 最终答案和来源阶段
- 每阶段完整 `StageOutcome` 轨迹
- 回退事件
- 总 token、总调用数和耗时
- 成本是否完整可知

## 4. Runner 如何执行 Policy

一个 policy 由五部分组成：

```json
{
  "name": "p3_cascade_real",
  "dataset": {"path": "...", "split": "test"},
  "sources": {"sc10": {}, "verifier": {}, "debate": {}},
  "steps": [
    {"id": "sc10", "use": "sc10", "params": {"n": 10}},
    {"id": "verify", "use": "verifier", "when": "disagree"},
    {"id": "debate", "use": "debate", "when": "low_confidence"}
  ],
  "gates": {
    "disagree": {"top1_share_lt": 0.9},
    "low_confidence": {"max_path_score_lt": 0.9}
  },
  "budget": {
    "max_tokens_per_question": 60000,
    "max_calls_per_question": 30
  }
}
```

### 4.1 执行流程

Runner 对每道题执行以下循环：

```text
创建 _State
for step in policy.steps:
    如果已超过预算: 记录 skipped，结束
    如果 step.when 门控不成立: 记录 skipped，继续
    取 step.use 对应的插件
    注入 step.params、stage_id、latest paths、all_paths、context
    调用 plugin.run(question, params, ctx)
    异常转换为 error StageOutcome
    observe(outcome):
        更新最终答案和来源
        用最新 confidence 替换旧门控指标
        累计 token 与调用数
        保存该阶段 paths
        retriever 阶段额外更新 context
        失败时记录保留旧答案的回退事件
    如果 accept 门控成立: 提前结束
如果没有答案: 反向查找最后一个非空阶段答案
返回 HarnessResult
```

### 4.2 Runner 注入的参数字段

每次调用插件时，Runner 都会把它自己的运行状态放进 `params`：

| 键 | 内容 |
|---|---|
| `stage_id` | 当前阶段的 policy id，例如 `sc10`、`verify` |
| `paths` | 最近一个非空阶段的路径，供 Verifier 或 Debate 使用 |
| `all_paths` | 按阶段 id 保存的全部历史路径，供 Vote 跨阶段合并 |
| `context` | 最近一个 Retriever 输出的 passages |

其余字段来自 `step.params`。因此插件既可以使用固定配置，也可以按阶段覆盖 `n`、`temperature`、`rounds` 等参数。

### 4.3 门控语义

门控表达式使用“指标名 + 比较后缀”：

```text
top1_share_lt    <
top1_share_lte   <=
margin_gt        >
margin_gte       >=
answer_none_is   ==
status_in        in
```

门控读取的是 `_State.metrics`。每次插件返回 `confidence` 时，Runner 会先清除上一阶段写入的指标，再写入本次指标，并补充：

- `status`：最新阶段状态
- `answer_none`：最新阶段是否没有答案

如果门控引用的指标尚未产生，条件直接判为不成立。这是保守策略，可避免在没有证据时误升级或提前收敛。

### 4.4 回退语义

回退分为两层：

1. 某阶段失败但 `_State.answer` 已有值时，Runner 保留旧答案，并记录 `fallbacks`。
2. 所有阶段结束后仍无答案时，Runner 从后向前查找最后一个非空阶段答案，来源标记为 `<stage>(fallback)`。

当前 `Policy.fallback` 字段会被解析并写入 manifest，但 `Runner.run_question()` 实际统一执行 `last_non_null`。如果以后需要“清空答案”“返回第一来源”等规则，需要在 Runner 中补上对应分支。

### 4.5 预算语义

预算只限制模型生成阶段的实际累计成本：

- `max_tokens_per_question`
- `max_calls_per_question`

检查发生在下一阶段开始前。若当前阶段把总量推过阈值，本阶段仍会完成，后续阶段才被跳过。因此预算是“停止继续升级”的闸门，不是对单次调用的硬截断。

## 5. 插件层

注册表位于 [`plugins/__init__.py`](plugins/__init__.py)：

| 插件类型 | 角色 | 支持模式 | 输出重点 |
|---|---|---|---|
| `agent` | reasoner | `live` | 单条推理轨迹和 `FINAL` 答案 |
| `self_consistency` | reasoner | `archive`、`candidates`、`live` | n 条路径、等权投票、共识指标 |
| `verifier` | scorer | `library`、`predictions`、`mock` | 路径分数、加权答案、置信度 |
| `debate` | debater | `archive`、`live` | 三角色路径、至少两票多数 |
| `ircot` | reasoner | `predictions` | 单条 IRCoT 预测和规范化答案 |
| `retrieval` | retriever | `null` | 当前为空检索插槽 |
| `vote` | aggregator | `path`、`source` | 跨阶段路径合并或来源加权投票 |
| `external` | 自定义 | 外部类 | 任意满足契约的第三方插件 |

`sources` 的键默认就是插件类型。一个 policy 需要同一插件的多个实例时，用 `plugin` 字段指定实际类型：

```json
{
  "sources": {
    "verifier_sc": {
      "plugin": "verifier",
      "kind": "predictions",
      "path": ".../n10_predictions.jsonl"
    },
    "verifier_debate": {
      "plugin": "verifier",
      "kind": "predictions",
      "path": ".../debate_predictions_v2.jsonl"
    }
  }
}
```

## 6. 算法模块内部结构

### 6.1 Agent

实现位于 [`plugins/agent.py`](plugins/agent.py)。

流程：

1. 根据是否有选项构造 system/user prompt。
2. 调用 OpenAI 兼容后端，默认允许 Qwen3 thinking。
3. 从模型最终回复中解析最后一条 `FINAL:`。
4. 把后端返回的 `reasoning_content` 和最终回复都保存到阶段 `extra`，便于 UI 展示。

它的定位是通用交互入口和单路径基线，不负责投票或过程验证。当前只有 `live` 模式，必须配置模型后端。

### 6.2 Self-Consistency

Harness 适配位于 [`plugins/self_consistency.py`](plugins/self_consistency.py)，独立实现位于 `../self-consistency/self_consistency/`。

#### 数据来源

| 模式 | 输入 | 是否含推理原文 | 用途 |
|---|---|---|---|
| `archive` | `paper_aqua_test254_seed42/summary.json` | 否，只有每题各样本答案 | 复现 greedy 和 SC 准确率 |
| `candidates` | `sc_test_n10/n40_candidates.jsonl` | 是 | Verifier 评分、集成投票 |
| `live` | Qwen3-8B 后端 | 是 | 任意题目在线采样 |

#### 在线流程

```text
4 组 Table 14 示例 + 目标题
    -> 同一提示独立采样 n 次
    -> TargetChoiceParser 解析每条答案
    -> 解析失败路径保留 answer=None
    -> Counter 等权投票
    -> 唯一最高票为答案，并列则弃权
```

默认采样参数与 SC 实验一致：

- `temperature=0.7`
- `top_p=1.0`
- `top_k=40`
- `max_tokens=32768`
- `enable_thinking=False`
- `stop=["\nQ:"]`

投票同时输出：

- `counts`：各选项票数
- `top1_share`：最高票占有效票比例
- `entropy`：答案分布熵
- `tie`：是否并列
- `n`：有效路径数

并列时 `answer=None`，Runner 保留上一阶段答案或最终回退。`archive` 模式只有答案，没有推理原文，因此送 Verifier 会得到 `no_valid_path`；需要 Verifier 时必须使用 `candidates` 或 `live`。

### 6.3 Verifier

Harness 适配位于 [`plugins/verifier.py`](plugins/verifier.py)，独立实现位于 `../verifier/verifier/core.py`。

#### 三种接入方式

| 模式 | 行为 |
|---|---|
| `predictions` | 读取已完成的真实 ThinkPRM 评分 JSONL，离线贴回路径，是当前主结果的主要方式 |
| `library` | 导入 `verifier.Verifier`，按需加载 ThinkPRM，可释放显存 |
| `mock` | 确定性伪评分，只用于测试和管线冒烟，manifest 会标记为 mock |

#### 真实评分流程

```text
Question + Path[]
    -> 推理原文按 splitter / think_mode 切分
    -> 空推理路径标记 empty_reasoning，不调用模型
    -> ThinkPRM 批量输出每条路径的 prefix_score
    -> 校验分数为 [0, 1] 内有限值
    -> 路径级直接使用，步级按配置 aggregate
    -> 按 weighted_voting 或 best_of_n 选择答案
    -> 返回 path_scores、answer、confidence、token_usage
```

支持的选择方法：

- `weighted_voting`：按答案汇总路径分数，总分最高者胜出。
- `best_of_n`：选择单条最高分路径的答案。

`predictions` 模式优先按 `path_id` 对齐；若一个都匹配不上且路径数量相同，则按顺序对齐。这用于兼容不同模块对辩论路径 id 的命名差异。

主要置信度：

- `top1_share`：最高答案权重占总权重比例
- `margin`：第一答案与第二答案的归一化差距
- `max_path_score`：所有有效路径中的最高分

AQuA 实验显示路径重排收益有限，但 `max_path_score` 对难题有区分度，因此 Harness 主要把它用于门控和辩论裁判，而不是无条件重排全部路径。

### 6.4 Multi-Agent Debate

Harness 适配位于 [`plugins/debate.py`](plugins/debate.py)，独立运行器位于 `../Multi-Agent-Debate/run_test_both.py`。

三个角色：

1. 直接求解
2. 检查单位和假设
3. 独立核对选项

两轮协议：

```text
Round 1: 三个角色各自看题并回答
Round 2: 每个角色读取自己的首轮回答 + 两位同伴回答的开头/结尾摘要
         再给一次独立答案
最终:    三个有效选项中出现至少 2 票才形成答案
```

每条回答按 UTF-8 字节截取，上限 540 字节，保留开头和结尾。两轮共 3 × 2 = 6 次模型调用。辩论不能简单用“最高票”收敛，因为三个角色可能分别是 A、B、C，此时必须返回 `answer=None`。

Harness 有两种来源：

- `archive`：读取 `runs/test_both/<budget>/item_XXXX.json`，按题号和轮次回放。
- `live`：通过统一后端重新执行三轮两轮辩论。

`archive` 的成本会累加当前轮及之前所有轮的调用，不把第二轮单独当作全部成本。没有多数时，`answer=None` 可触发 `answer_none_is: true` 门控，进入 Verifier 裁判。

### 6.5 IRCoT

IRCoT 的生成链路不是 Harness Runner 内部的简单循环，而是独立 CommaQA 状态图。Harness 通过 [`plugins/ircot.py`](plugins/ircot.py) 读取它已经生成的 prediction JSON。

#### 多跳检索状态图

```mermaid
flowchart LR
    A["BM25 检索<br/>累积相关段落"] --> B["CoT 生成<br/>每次生成一个句子"]
    B --> C{"退出控制器<br/>出现最终答案<br/>或达到句数上限?"}
    C -- 否 --> A
    C -- 是 --> D["复制原问题"]
    D --> E["基于累积上下文回答主问题"]
    E --> F["答案解析"]
```

关键实现：

- `RetrieveAndResetParagraphsParticipant` 执行 BM25 检索，支持累积段落和去重。
- `StepByStepCOTGenParticipant` 每次只保留模型生成的第一句，把已有推理和检索上下文继续拼到下一轮 prompt。
- `StepByStepExitControllerParticipant` 检查最后一句是否命中答案正则、是否为空，或是否达到最大句数。
- `BestFirstDecomposer` 用状态堆驱动 `ParticipantModel.query()`，直到到达结束状态。

当前归档的多跳实验使用 `ircot_qa`、BM25 每轮 2 段、2 个 distractor、累积上限 15 段。HotpotQA、2WikiMultiHopQA、MuSiQue 各 500 题。

#### AQuA 的特殊口径

AQuA 没有外部知识语料，因此实际配置从 `copy_question` 直接到 `llmqa`，不执行 BM25 检索。它使用 `nor_qa` 和与 Self-Consistency 相同的 Table 14 四示例 CoT 提示。

因此：

- AQuA 的 212/254 是无检索单路径对照，不能作为“检索增强有效”的证据。
- 检索增强结论应看 HotpotQA、2WikiMultiHopQA 和 MuSiQue。
- Harness 的 `p6_ircot` 只负责回放 prediction 并用 IRCoT 自己的 `normalize_choice()` 解析选项。

IRCoT prediction 是 `{question_id: 推理文本}` 字典，Harness 按题号尾部的数字映射到数据集行号，然后生成一条 `Path`。由于该生成器没有回传逐题 token，回放阶段标记 `cost_known=False`。

### 6.6 Vote / Ensemble

实现位于 [`plugins/vote.py`](plugins/vote.py)。它从 `params["all_paths"]` 合并多个历史阶段，而不是只看最近阶段。

两种模式：

| 模式 | 行为 | 适用场景 |
|---|---|---|
| `path` | 把所有来源的所有路径直接合并投票 | SC@10 与单条 IRCoT 这类路径级合并 |
| `source` | 每个来源先内部投票，再把每个来源的多数答案当作一票，可加权 | SC、IRCoT、Debate 错误来源不同，避免路径多的来源压倒其他来源 |

例如：

```json
{
  "from": ["sc40", "ircot", "debate"],
  "mode": "source",
  "weights": {"sc40": 10, "ircot": 2, "debate": 1},
  "ties": "abstain"
}
```

平票规则：

- `abstain`：返回 `None`，Runner 保留上一阶段答案。
- `first`：使用 `from` 中第一个可投票来源的答案。
- 指定阶段 id：使用该阶段自己的多数答案。

这解释了为什么某些集成策略在报告准确率时包含“平票回退到上一阶段”的贡献。严格弃权口径与带平票规则口径必须分开表述。

## 7. 典型策略拓扑

| Policy | 拓扑 | 说明 |
|---|---|---|
| `p0_greedy` | SC archive greedy | 单路径成本与准确率基线 |
| `p1_sc10` / `p1_sc40` | SC archive | 复现 10 路和 40 路多数投票 |
| `p2_verify_real` | SC candidates → Verifier predictions | 全量 ThinkPRM 重排 |
| `p3_cascade_real` | SC@10 → 分歧时 Verifier → 低置信时 Debate | 自适应级联 |
| `p4_debate_2048` | Debate archive | 纯三角色两轮辩论 |
| `p6_ircot` | IRCoT predictions | AQuA 无检索对照 |
| `p7_budget_cascade` | SC@10 → Verifier → 低置信时 SC@40 | 用更多采样替代辩论 |
| `p8_debate_referee` | Debate → 无多数时 Verifier 裁判 | 当前唯一统计显著的模块协同结果 |
| `p9_debate_verify_all` | Debate → 全量 Verifier | 成本更高，最终结果与 p8 相同 |
| `p10_sc_ircot_ensemble` | SC@10 + IRCoT → path vote | 同权重路径级集成 |
| `p11_escalate_ircot` | SC@10 → 分歧时 IRCoT | 第三方提示只在分歧题触发 |
| `p12_hetero_ensemble` | SC@40 + IRCoT + Debate → source vote | 10:2:1 加权集成 |
| `p13_hetero_light` | SC@10 + IRCoT + Debate → source vote | 等权、无需 PRM，成本较低 |
| `p14_agent_live` | Agent live | 任意问题交互入口 |
| `p15_sc_live` | SC live n=3 | 在线少样本 SC |
| `p16_sc_debate_live` | SC live → 无共识时 Debate live | 在线自适应升级 |
| `p17_debate_live` | Debate live | 在线辩论 |

### 7.1 自适应级联示例

`p3_cascade_real` 是理解 Runner 的最佳例子：

```text
SC@10
  ├─ top1_share >= 0.9：保留 SC 答案
  └─ top1_share < 0.9
       -> Verifier
          ├─ max_path_score >= 0.9 且 margin >= 0.5：提前接受
          └─ max_path_score < 0.9
               -> Debate@2048
```

门控不是由代码写死，而是 policy 的 `when` 与 `gates`。同一个 Debate 插件也可以出现在纯辩论、级联、在线交互或裁判策略中。

### 7.2 辩论裁判示例

`p8_debate_referee` 先执行完整辩论：

```text
Debate
  ├─ 三角色中至少两票一致：直接使用辩论答案
  └─ 没有多数
       -> Verifier 对三条辩论路径评分并选答案
```

对应门控是：

```json
{"debate_no_majority": {"answer_none_is": true}}
```

这里用的不是 `ok=False`。辩论本身正常完成，只是未形成多数，所以 `ok=True`、`answer=None`。

## 8. 模型后端与在线/离线边界

### 8.1 在线后端

[`backends/__init__.py`](backends/__init__.py) 提供 OpenAI Chat Completions 兼容客户端：

- 支持 `${ENV_NAME}` 环境变量展开
- 自动加载仓库根 `.env` 和 `ircot/.env`
- shell 环境变量优先
- 5xx、429、连接错误使用指数退避重试
- 4xx 非 429 直接失败
- 同时返回 `text`、`reasoning_content`、`usage` 和延迟

### 8.2 离线回放

以下路径不需要模型后端：

- SC `archive` / `candidates`
- Debate `archive`
- IRCoT `predictions`
- Verifier `predictions`
- Vote / Ensemble

这使 AQuA 主结果可以在没有 GPU 的机器上复现。需要注意，回放的是已有算法产物，不是重新执行算法。

## 9. 产物与可复现性

每次 `run_dataset()` 在输出目录写入：

| 文件 | 内容 |
|---|---|
| `manifest.json` | policy 内容与哈希、数据哈希、git commit、Python/平台、mock 组件 |
| `traces.jsonl` | 每题最终答案、来源、阶段轨迹、confidence、成本、回退 |
| `summary.json` | 准确率、来源分布、阶段归因、token/call 统计、回退统计 |

评测层的核心指标：

- `correct` / `accuracy`
- 最终答案的 `sources`
- 每阶段 `ran`、`skipped`、`answered`、`fixed`、`broke`、`errors`
- token 和 calls 的总量与每题均值
- 回退事件数量与类型
- `cost_known` 是否全量可知

`compare_runs()` 对两次运行按题号取交集，计算准确率差、token 差、McNemar `a_only`、`b_only` 和精确 `p_value`。

## 10. 扩展新推理模块

### 10.1 内置插件方式

1. 在 `harness/plugins/` 新建模块。
2. 实现 `run(question, params, ctx) -> StageOutcome`。
3. 从 `params` 读取 `paths`、`all_paths`、`context`。
4. 用 `confidence` 暴露可供门控使用的数值指标。
5. 在 `plugins/__init__.py` 注册类型。
6. 在 policy 的 `sources` 和 `steps` 中声明配置与阶段。

最小骨架：

```python
from ..contracts import StageOutcome


class MyReasoner:
    name = "my_reasoner"
    kind = "reasoner"

    def __init__(self, cfg, ctx):
        self.cfg = cfg
        self.ctx = ctx

    def run(self, question, params, ctx):
        answer = "A"
        return StageOutcome(
            stage=params.get("stage_id", "my_reasoner"),
            kind="reasoner",
            ok=True,
            status="ok",
            answer=answer,
            confidence={"top1_share": 1.0},
        )
```

### 10.2 外部插件方式

policy 中使用 `kind: "external"`，配置模块路径、模块名和类名：

```json
{
  "sources": {
    "custom": {
      "kind": "external",
      "path": "my_module",
      "module": "my_module.plugin",
      "class": "MyPlugin",
      "config": {"k": 4}
    }
  }
}
```

外部类同样需要 `__init__(config, ctx)` 和 `run(question, params, ctx)`。这样不需要修改 Runner、Policy 和 Eval，只需要提供统一结果契约。

### 10.3 接入前检查

- 是否有完整 `reasoning`，还是只有答案字母
- 是否能提供真实 token；不能时是否设置 `cost_known=False`
- 失败时返回 `ok=False` 还是 `ok=True, answer=None`
- `confidence` 指标在无答案或并列时是否仍然有定义
- 路径 `path_id` 是否稳定，供 Verifier 回填分数
- 回放数据是否按 `question.id` 或 `question.row` 可靠对齐
- 是否混用了检索与非检索实验口径

## 11. 当前实现中的关键边界

1. **AQuA 与多跳数据不能混表理解**：AQuA 的 IRCoT 配置是无检索单路径，多跳数据才包含 BM25 交错检索。
2. **SC 回放不等于可验证候选**：`summary.json` 存档只有答案，Verifier 需要 `candidates.jsonl` 中的推理原文。
3. **Debate 的 `ok=True` 不等于有答案**：三票分别不同时没有多数，必须通过门控交给裁判或回退。
4. **Vote 平票默认弃权**：报告中的集成准确率可能受 Runner 保留上一阶段答案影响，需注明口径。
5. **成本可比性依赖 `cost_known`**：IRCoT 回放、SC archive、部分 Verifier 产物没有完整 token，不能直接与在线全成本实验比较。
6. **mock Verifier 不能写入正式结论**：manifest 的 `mock_components` 会记录 mock 来源。
7. **`Policy.fallback` 尚未改变执行分支**：当前最终兜底统一为最后一个非空阶段答案。

## 12. 推荐阅读与验证顺序

先读控制面：

1. [contracts.py](contracts.py)
2. [policy.py](policy.py)
3. [runner.py](runner.py)
4. [plugins/self_consistency.py](plugins/self_consistency.py)
5. [plugins/verifier.py](plugins/verifier.py)

再读算法面：

1. `../self-consistency/self_consistency/parser.py`
2. `../verifier/verifier/core.py`
3. `../Multi-Agent-Debate/run_test_both.py`
4. `../ircot/commaqa/inference/model_search.py`
5. `../ircot/commaqa/inference/ircot.py`

最后用离线策略验证完整链路：

```bash
python -m harness policies
python -m harness demo --policy harness/configs/p3_cascade_real.json --question 114
python -m harness run --policy harness/configs/p8_debate_referee.json
python -m harness run --policy harness/configs/p13_hetero_light.json
python -m unittest discover -s harness/tests -t .
```

详细实验数字见 [RESULTS.md](RESULTS.md)，测试分层见 [TESTING.md](TESTING.md)，在线交互路由见 [README.md](README.md)。
