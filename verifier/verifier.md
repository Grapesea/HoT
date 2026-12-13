# Verifier模块设计方案

> 当前实现说明：第一版由 ThinkPRM 适配器将官方评分转换为统一的 `path_score`，默认采用独立的 `structured` 结构感知切分模块（`verifier/splitter.py`），两种选择策略共用相同评分。公共配置无需指定评分来源，省略 `scoring.aggregation`，输出 `aggregation_method=None`。步骤连续分数聚合仍属后续研究，不将 0/1 标签视为连续概率。实际调用配置见 `examples/thinkprm.json`，开发进度与接口说明见 [DEVELOPMENT.md](verifier/DEVELOPMENT.md)。以下保留完整研究方案，未实现的备选模型和后端不属于当前交付。

> 当前主实验使用 `n_verify=1`、`temperature=0.0`。单次评分失败不重试，保留验证文本和失败原因，从其他有效路径中选择；没有可选路径时返回 `answer=None`、`status="no_valid_path"`。Harness 已实现回退：保留上一阶段答案并记录逐题 `fallbacks`。AQuA test 254 题的 n10/n40 全量结果、辩论候选评分和复现命令见 [results/sc_aqua_test254/README.md](results/sc_aqua_test254/README.md)。

## 1. 项目目标

基于《Making Large Language Models Better Reasoners with Step-Aware Verifier》与《Process Reward Models That Think》提出的思路，构建一个以生成式过程奖励模型（**ThinkPRM**）为核心的思维链验证模块。

模块接收Self-Consistency等推理模块生成的候选推理路径，利用ThinkPRM生成验证思维链并对推理步骤与最终结果进行评分，通过不同的评分聚合与答案选择策略提高最终推理准确率。

主要研究以下问题：

- 引入ThinkPRM后，能否进一步提高Self-Consistency的推理准确率？
- 生成式验证（ThinkPRM）在不同步骤评分聚合策略下表现有何差异？
- Weighted Voting与Best-of-N分别适用于什么情况？
- 推理步骤的切分方式是否影响ThinkPRM的过程验证效果？
- 验证阶段的推理预算（如验证思维链长度、单路径多次验证采样）如何影响准确率与开销？

本项目直接使用已有的开源模型权重，不进行模型训练。重点研究ThinkPRM的适配部署、推理验证、评分策略和最终答案选择，并将模块接入小组的Agent Harness。

## 2. 与Self-Consistency模块的接口约定

### 2.1 问题数据格式

```python
question = {
    "id": "aqua_001",
    "question": "题目原文",
    "options": {
        "A": "...",
        "B": "...",
        "C": "...",
        "D": "...",
        "E": "..."
    }
}
```

对于非选择题，`options` 设为 `None`。

标准答案与参考解题过程由数据集及评估模块单独保存，不传入生成模型和Verifier。

#### 选择题选项序列化规范

由于主流开源数学奖励模型主要在开放式数学题上训练，若仅传入题干而不包含选项，当推理路径末尾给出“因此选C”时，模型无法判断选项字母对应的具体数值，极易产生误判。

因此，Verifier模块在预处理阶段必须实现统一的题目序列化函数 `format_question(question)`：

- 当 `options` 不为 `None` 时，按固定格式将所有选项拼接至题干末尾，例如：
  ```text
  <题目原文>

  Options:
  A) ...
  B) ...
  C) ...
  D) ...
  E) ...
  ```
- 当 `options` 为 `None` 时，直接使用原始题干。
- 所有模型适配器均接收序列化后的完整题目文本，确保不同模型在选择题上的输入信息一致。

### 2.2 候选推理路径格式

```python
paths = [
    {
        "path_id": "0",
        "prompt_id": "0",
        "reasoning": "完整的原始推理文本",
        "answer": "A"
    },
    {
        "path_id": "1",
        "prompt_id": "1",
        "reasoning": "完整的原始推理文本",
        "answer": "C"
    }
]
```

字段说明：

| 字段 | 类型 | 含义 |
|---|---|---|
| path_id | str | 当前问题下的路径唯一标识 |
| prompt_id | str | 生成路径所使用的Prompt编号 |
| reasoning | str | 完整的原始推理文本 |
| answer | str或None | 解析并规范化后的最终答案 |

保留所有候选路径，不去重，不提前根据答案筛选。无法解析最终答案时将 `answer` 设为 `None`。

Self-Consistency模块不需要进行推理步骤切分，也不需要适配特定Verifier模型的输入格式。

### 2.3 多Prompt采样接口

```python
def generate_paths(
    question: dict,
    sampling_configs: list[dict]
) -> list[dict]:
    ...
```

该部分由负责Self-Consistency的同学实现，Verifier直接复用其生成结果。采样模块应支持固定Prompt多次采样、多种Prompt采样及不同 `temperature` 配置。

## 3. Verifier支持的模型类型

### 3.1 生成式过程奖励模型（Generative PRM，主力）

以 **ThinkPRM** 为代表。模型接收序列化后的题目与切分好的推理步骤，先通过自回归生成一段**验证思维链（Verification CoT）**，逐步核查每一步的逻辑与计算，最后输出各步骤的正确性判断（及对应的概率/标签）：

$$P = [p_1, p_2, \dots, p_T]$$

随后利用评分聚合函数 $A$，将步骤评分转换为统一的路径评分：

$$S = A(P)$$

### 3.2 判别式奖励模型（ORM / PRM / OPRM，备选）

保留对传统判别式模型（单次前向传播输出标量或token分类概率）的接口兼容性，便于后续若时间充裕时补充对照实验。

## 4. 模型选型

### 4.1 主力模型：ThinkPRM（必做）

| 模型 | 类型 | 参数量 | 用途 |
|---|---|---:|---|
| **ThinkPRM-1.5B** | 生成式 PRM | 1.5B | 核心主力模型（轻量高效，可本地部署） |
| **ThinkPRM-14B**（可选） | 生成式 PRM | 14B | 若服务器显存充足，用于规模对照 |

- **对应论文**：*Process Reward Models That Think*（[https://arxiv.org/abs/2504.16828](https://arxiv.org/abs/2504.16828)）
- **官方代码仓库**：[https://github.com/mukhal/ThinkPRM](https://github.com/mukhal/ThinkPRM)
- **核心优势**：
  - 仅用约1K合成验证思维链微调，1.5B规模即可在过程验证基准上比肩甚至超越部分7B判别式PRM。
  - 官方仓库已提供完整的推理与评分封装，工程接入成本低。
  - 属于标准因果语言模型（CausalLM），无需魔改模型分类头，兼容主流推理加速引擎。

### 4.2 备选模型（暂不实现，视实验进度决定）

以下判别式模型降级为备选，仅在完成ThinkPRM全流程实验与Harness集成后，若有余力做“生成式 vs. 判别式”对照实验时再按需接入：

| 模型 | 类型 | 参数量 | 备选用途 |
|---|---|---:|---|
| Skywork-PRM-1.5B | 判别式 PRM | 1.5B | 同尺寸判别式对照 |
| Qwen2.5-Math-PRM-7B | 判别式 PRM | 7B | 高性能判别式PRM对照 |
| NVIDIA AceMath-7B-RM | 判别式 ORM | 7B | 结果监督对照 |
| Llemma-7B系列（ORM/PRM/OPRM） | 判别式 | 7B | 监督方式消融对照 |

## 5. 模型部署与适配

### 5.1 部署方式

由于主力模型 **ThinkPRM** 本质上是标准的生成式语言模型（需要自回归生成较长的验证思维链），**强烈建议优先使用 vLLM**（或兼容的批量推理引擎）进行本地部署与批量生成，以获得高吞吐量；同时保留 PyTorch + Hugging Face Transformers 作为轻量调试/兜底后端。

> 注：原方案因需适配多个结构各异的判别式奖励头而排斥 vLLM；切换为 ThinkPRM 主力后，vLLM 不再存在结构兼容性障碍，且能将长思维链验证的耗时降低数倍。

第一版实现为 Python 模块，直接封装官方 `ThinkPRM` 推理逻辑并暴露给 Harness 调用。

### 5.2 模型适配器

当前阶段只需实现 `ThinkPRMAdapter`，继承统一基类以便未来扩展备选模型：

```python
class BaseVerifier:
    def load(self):
        raise NotImplementedError

    def score(self, question, path):
        raise NotImplementedError

    def score_batch(self, question, paths):
        raise NotImplementedError

    def unload(self):
        raise NotImplementedError
```

`ThinkPRMAdapter` 内部负责：
1. 调用 `format_question()` 序列化题目与选项。
2. 将切分好的推理步骤组装为 ThinkPRM 所需的验证 Prompt。
3. 调用 vLLM / Transformers 批量生成验证思维链（支持对单条路径采样 `k` 次验证并取平均，提升稳定性）。
4. 解析验证思维链中的步骤级判定结果，提取 `step_scores` 与 `outcome_score`。

### 5.3 统一评分格式

在原有字段基础上，包含 `verification_cot`（保存 ThinkPRM 生成的验证思维链）、精确 Token 统计（`prompt_tokens`、`completion_tokens`、`total_tokens`）以及停止状态（`finish_reason` 为 `'stop'` 自然停止或 `'length'` 长度截断，及布尔标记 `truncated`），便于开销分析、截断排查与报告案例展示：

```python
@dataclass
class VerificationResult:
    path_id: str

    outcome_score: float | None = None
    step_scores: list[float] | None = None
    steps: list[str] | None = None
    verification_cot: list[str] | None = None

    path_score: float | None = None
    step_labels: list | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str | None = None
    truncated: bool | None = None
    status: str = "ok"
    failure_reason: str | None = None
```

本地集成对官方 vLLM 版 `ThinkPRM.predict_correctness_batch` 采用与论文实验端一致的两阶段受控判定（第一阶段生成 `<think>` 验证过程直至停止或达到生成上限，第二阶段补齐 `</think>\nIs the solution correct?` 并约束二选一输出 `' Yes'/' No'` 概率），避免长思维链截断时误取中间文本 token 或因缺失相反标签 logprob 触发异常。实际实现同时在单题返回字典与离线评估报告中汇总 `token_usage`（含总 token 数与截断路径数/截断率），并将逐路径结果持久化缓存为 JSONL，确保后续选择策略消融实验无需重跑模型。

### 5.4 本地运行与资源管理

- ThinkPRM-1.5B 在 BF16/FP16 下显存占用极低（约 3–4 GB），可在本地单卡流畅运行；借助 vLLM 的 Continuous Batching，可一次性并发验证一道题的全部 $N$ 条候选路径。
- 初始化时加载一次权重，运行期间不切换模型，结束时调用 `unload()` 释放显存。

## 6. 推理步骤切分

推理步骤切分独立封装为 `verifier/splitter.py`，对外保持 `split_steps(text, strategy='structured') -> list[str]` 接口（并兼容提供带诊断元数据的 `split_steps_with_meta`）。ThinkPRM 需要将候选推理路径按步骤组织后送入验证 Prompt，由 Verifier 内部统一完成，不要求 Self-Consistency 模块提前切分。

切分流水线依次执行：**`<think>` 标签检测与处理**（兼容 Qwen3 等模型残留的空 `<think></think>`、变形标签 `< thi nk >` / `< think >`、泄漏的草稿思考段，以及直接采用 `<think>` 内部推导的场景，可通过 `scoring.think_mode` 在 `auto` / `prefer_answer` / `prefer_think` / `strip_tags` 间切换）→ **LaTeX 公式/代码块与缩写掩码保护** → **按策略切分** → **悬空导引句合并与 `Step k:` 前缀规范化**。

支持四种切分策略：

| 策略 | 实现方式 |
|---|---|
| Structured（默认） | 自适应结构优先级切分（显式 `Step k:`/列表项 > 段落/多行推导 > 数学安全句界），自动合并冒号导引句/孤立标题并控制最大步数 |
| Paragraph | 根据段落或双换行符（`\n\n`）切分（保护跨行公式与代码块） |
| Sentence | 按句末标点切分，保护小数、货币金额、常见缩写、行内序号与数学表达式 |
| Hybrid | 综合单换行与安全句末标点切分，作为细粒度消融对照 |

默认采用 **Structured**，同时保留其余三种策略用于粒度消融实验。若清洗与切分后步骤为空（如仅含空 `<think></think>`），统一标记 `status="empty_reasoning"` 而非送入模型。

## 7. 步骤评分聚合策略

对于一条包含 $T$ 个推理步骤的路径，设模型返回的步骤评分为 $p_1$ 至 $p_T$。支持以下五种聚合策略：

| 策略 | 计算方式 | 特点 |
|---|---|---|
| Last | 最后一步评分 | 关注最终推理状态 |
| Mean | 算术平均 | 衡量整体质量 |
| Min | 最低步骤评分 | 强调最严重的错误 |
| Product | 所有步骤评分的乘积 | 累积步骤错误风险 |
| Geometric Mean | 步骤评分的几何平均 | 减轻Product的长度偏差 |

暂定初始设置：Weighted Voting 默认使用 Product（对数空间计算防下溢），Best-of-N 默认使用 Min，其余作为消融对照，最终根据验证集确定最佳策略。

## 8. 最终答案选择与置信度输出

本模块只实现 Weighted Voting 和 Best-of-N（Majority Voting 由 Self-Consistency 模块负责）。

### 8.1 Weighted Voting

$$W(a) = \sum_{a_i = a} S_i, \quad a^* = \arg\max_a W(a)$$

### 8.2 Best-of-N

$$i^* = \arg\max_i S_i, \quad a^* = a_{i^*}$$

### 8.3 置信度指标输出

为支持上层 Agent Harness 进行低置信度升级，Verifier 返回以下标准化置信度指标 `confidence`：

- `top1_share`：最高票权答案占总票权的比例 $\frac{W(a_{(1)})}{\sum_a W(a)}$（Best-of-N下为最高路径得分）。
- `margin`：Weighted Voting 下为第一名与第二名答案的累积票权差除以总票权；唯一有效答案且总票权大于零时为 `1.0`，总票权为零时为 `0.0`。Best-of-N 下先对每个有效答案取最高有效路径分，再计算获胜答案与其他答案中最高分之差；唯一有效答案时取其最高分，无有效答案或最高分不大于零时为 `0.0`。
- `max_path_score`：参与选择的有效路径中的最高路径评分，无有效路径时为 `0.0`。

两种选择模式的置信度含义不同，Harness 应分别设定阈值；这些指标不代表校准后的正确概率。空推理保留在结果中，标记 `status="empty_reasoning"`、`path_score=None`，不送入模型、不参与选择。

## 9. 对外调用接口

对外调用方式与返回结构保持不变，Harness 无需感知底层是生成式还是判别式模型。仅在配置文件中为 ThinkPRM 增加 `generation` 生成参数段：

```python
verifier = Verifier(config)

result = verifier.verify(
    question=question,
    paths=paths
)
```

ThinkPRM 配置示例：

以下常用字段均可省略，代码会填入所示默认值；生成参数也默认采用单次、温度零的验证。模型与缓存路径默认按模块代码的位置定位，始终指向本 verifier 文件夹内的 models/ThinkPRM-1.5B 与 cache/scores.jsonl，因此示例省略路径字段。显式填写的相对路径则相对当前工作目录，绝对路径直接使用。模型目录须已经存在，缓存目录在首次写入时创建。高级运行参数见 DEVELOPMENT.md。

```yaml
verifier:
  model: launch/ThinkPRM-1.5B

scoring:
  splitter: structured

selection:
  method: weighted_voting

```

统一返回结构的步骤级评分扩展示意如下。当前 ThinkPRM 的 `step_scores`、`outcome_score` 与 `aggregation_method` 为 `None`，不执行示意中的 Product：

```python
{
    "answer": "C",
    "model": "khalil-research/ThinkPRM-1.5B",
    "selection_method": "weighted_voting",
    "aggregation_method": "product",
    "confidence": {
        "top1_share": 0.8293,
        "margin": 0.6586,
        "max_path_score": 0.884352
    },
    "path_scores": [
        {
            "path_id": "0",
            "answer": "A",
            "outcome_score": 0.15,
            "step_scores": [0.91, 0.23, 0.87],
            "path_score": 0.182091
        },
        {
            "path_id": "1",
            "answer": "C",
            "outcome_score": 0.92,
            "step_scores": [0.98, 0.96, 0.94],
            "path_score": 0.884352
        }
    ],
    "answer_scores": {
        "A": 0.182091,
        "C": 0.884352
    }
}
```

## 10. 开发顺序

**第一阶段：搭建公共框架与接口**
完成输入输出数据结构、AQuA 题目选项序列化、步骤切分、评分聚合、两种答案选择算法及置信度计算，使用模拟评分跑通单元测试。

**第二阶段：接入 ThinkPRM**
基于官方仓库（[https://github.com/mukhal/ThinkPRM](https://github.com/mukhal/ThinkPRM)）实现 `ThinkPRMAdapter`，优先使用 vLLM 跑通 `ThinkPRM-1.5B` 的批量推理、验证思维链解析与 JSONL 缓存。

**第三阶段：开展核心实验与接入 Harness**

主实验固定同一批候选路径，比较 Majority Voting、ThinkPRM + Weighted Voting 与 ThinkPRM + Best-of-N。生成模型、Prompt、采样温度、候选数与随机种子保持一致，候选集持久化后重复使用。记录准确率、验证耗时、验证 token 数，以及候选池至少包含一个正确答案的题目比例（纯选择方法的准确率上限）。标准答案仅用于离线评估。

第一版两种选择策略均直接使用适配器提供的路径评分，官方评分字段的映射在适配器内部处理。后续若实现连续步骤评分，比较选择策略时固定聚合方法，比较聚合方法时固定选择策略，避免同时改变两个因素。配置选择使用验证集，测试集只用于最终报告。
读取 Self-Consistency 模块生成的候选路径，在目标数据集上完成 ThinkPRM 的主实验与消融实验（切分策略、聚合策略、Weighted Voting vs. Best-of-N、验证预算分析等），并将模块无缝接入小组的 Agent Harness。

**后续扩展（按需）**
在以上主线全部稳定完成后，再视剩余时间与算力情况，决定是否补充 `ThinkPRM-14B` 或其他备选判别式模型进行横向对比。

## 11. 可选扩展项（暂不列入主方案）

### 11.1 基于温度缩放Softmax的评分归一化与统一答案选择

在单题内的所有候选路径上引入带温度系数 $\tau$ 的 Softmax 权重映射：

$$w_i = \frac{\exp(S_i / \tau)}{\sum_{j=1}^{N} \exp(S_j / \tau)}$$

可在形式上统一 Majority Voting（$\tau \to \infty$）、Weighted Voting（中等 $\tau$）与 Best-of-N（$\tau \to 0$），并避免不同评分尺度带来的数值问题。

### 11.2 步级早停与重采样（Step-Level Early Stopping / Resampling）

在生成过程中逐段调用 Verifier，一旦某一步骤得分低于设定阈值即中断当前废路径并重采样，将算力集中在更有希望的推理分支上。

### 11.3 缓存流式加载精简与跨题批量验证接口（`verify_batch`）

- **缓存流式读取与轻量身份落盘**：将持久化缓存 `scores.jsonl` 初始化时的全量读取切分升级为逐行流式读取，落盘时仅保留 SHA-256 哈希键与轻量配置元信息（不重复存储候选路径全文），降低大规模多组实验累积下的内存与磁盘占用。
- **跨题批量验证接口（`verify_batch`）**：在保留单题在线调用接口 `verify(question, paths)` 的基础上，扩展支持一次传入多道题目的候选路径合并送入 vLLM 推理，当上层 Harness 开启高共识跳过或局部剪枝（每道题仅剩少量分歧路径送审）时，仍可充分吃满 Continuous Batching 的并行吞吐。

## 12. 参考文献

[1] Khalifa, M., et al. Process Reward Models That Think. TMLR / arXiv:2504.16828, 2025.  
https://arxiv.org/abs/2504.16828  
官方代码：https://github.com/mukhal/ThinkPRM

[2] Wang, X., et al. Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR, 2023.  
https://arxiv.org/abs/2203.11171

[3] Li, Y., et al. Making Large Language Models Better Reasoners with Step-Aware Verifier. ACL, 2023.  
https://arxiv.org/abs/2206.02336

[4] Lightman, H., et al. Let's Verify Step by Step. ICLR, 2024.  
https://arxiv.org/abs/2305.20050

[5] ProcessBench: Identifying Process Errors in Mathematical Reasoning.  
https://arxiv.org/abs/2412.06559
