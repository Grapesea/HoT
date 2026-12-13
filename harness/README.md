# Harness：多模块编排与评测框架（已实现 v1.0）

> 模块负责人：Harness / 编排（本组 5 人：4 人各做一个算法模块，1 人做编排与评测）
> 对应选题：选题二「基于大语言模型的思维链推理」
> 覆盖内容：多路径 + Self-Consistency、Verifier、Multi-Agent Debate、IRCoT 四类插件，以及 BONUS「agentic task 上的 harness engineering」
> 状态：已实现。24 套策略可回放；84 项离线测试通过；AQuA test 254 题主结果见 [RESULTS.md](RESULTS.md)

---

## 0. 一句话定位

三个模块分别解决了「怎么生成多条路径」（SC）、「怎么给路径打分」（Verifier）、「怎么让多个角色互相质证」（Debate），
但**没有人决定一道题该走哪条路、失败时退到哪一步、这一题花了多少 token**。

Harness 就是这一层：把三种能力包装成统一接口，用置信度门控按需升级，把每道题的轨迹、成本、回退原因完整记录下来，
用来支撑报告里的「准确率—开销」权衡分析、逐阶段归因和消融实验。

它不是一个工具箱，而是一个**会做决策的执行器**：同样的三个模块，加上编排策略后应该得到
「准确率接近 SC@40，成本接近 SC@5」的结果。

### 0.1 「Harness」这个词到底指什么

英文原义是**挽具 / 马具**——把马的力量套到车上，控制方向与力度。软件里有三个相近用法：

- `test harness`：**测试夹具**，把被测程序装进去、喂输入、收输出，保证可复现；
- agent / LLM 语境（课程 BONUS 引的那类教程）：**模型外面那层工程骨架**——循环、工具调用、上下文与状态管理、日志、评测；
- 本项目：把三个算法模块装成一个系统的**编排层 + 评测框架**。

中文没有单一对应译名，「挽具 / 装具 / 测试夹具 / 运行框架 / 编排层」都有人用；写报告时建议直接用英文并加一句中文解释。

它和三个算法模块的分工，一句话就能分清：

| 谁 | 回答的问题 | 产出 |
|---|---|---|
| SC / Verifier / Debate | 「**我**能算出什么」 | 候选路径、路径分数、辩论结果 |
| **Harness** | 「这道题该**信谁**、花多少钱、留下什么证据」 | 最终答案 + 决策轨迹 + 成本账本 |

一个类比：**医院分诊台**。分诊台不治病，但它决定你挂普通号还是专家号、要不要做 CT、以及这一天医院花了多少钱。
没有分诊台，要么所有病人都去做 CT（= SC@40，4.25M token），要么都只看普通号（= greedy，77.95%）。

所以 Harness 有一个容易误解的地方：**它从不自己产生任何答案**。它的全部工作就是「选择、组合、回退、记录、评估」。

---

## 1. 仓库现状

### 1.1 已交付内容

| 能力 | 状态 | 证据 |
|---|---|---|
| 统一契约与执行器 | 已实现 | `contracts.py`、`policy.py`、`runner.py`、`trace.py` |
| 无 GPU 回放与真实产物评测 | 已实现 | 84 项测试，约 3 秒完成；SC / Verifier / Debate / IRCoT 均有回放入口 |
| 自适应级联 | 已实现 | `p3_cascade_real` 在 AQuA test 上 221/254，8,245 token/题 |
| Debate referee | 已实现 | `p8_debate_referee` 相对多数投票 +6 题，McNemar `p=0.031` |
| IRCoT 插件与完整 AQuA 评测 | 已实现 | `plugins/ircot.py`、`p6_ircot`、`ircot/RESULTS.md` |

仓库不再依赖“先合并哪个分支”的历史步骤。复现以当前工作树中的模块、配置和存档产物为准。

### 1.2 模块接口与状态

| 模块 | 入口 | 可直接复用的部分 | 运行依赖 | 已存档结果（AQuA test，254 题） | 缺口 |
|---|---|---|---|---|---|
| Self-Consistency | `python -m self_consistency.generate` / `.score` | `parser.py: TargetChoiceParser`（答案抽取）、`generate.py: make_prompt`（4-shot Table-14 提示）、采样参数 `T=0.7, top_k=40, max_tokens=32768` | vLLM + 2 张 GPU（脚本写死 CUDA 4,5） | greedy 77.95%（198）；SC@40 87.40%（222） | 只有整批脚本，没有「给一道题生成 n 条路径」的函数；run 目录内的 `indices` 是**乱序排列**（`[163, 28, 6, ...]`），下游必须按 index 对齐 |
| Verifier | `Verifier(config).verify(question, paths)` | 完整库接口：`path_scores` / `confidence{top1_share, margin, max_path_score}` / `token_usage` / `status`；支持 `adapter=` 注入模拟评分器 | ThinkPRM-1.5B + vLLM | n10/n40 全量结果与辩论候选评分已存档 | `no_valid_path` 由 Harness 回退并记录 |
| Multi-Agent Debate | `run_test_both.py` | 3 角色 × 2 轮的角色提示词与 `FINAL: X` 解析协议 | HTTP `http://127.0.0.1:18080/v1/chat/completions`（Qwen3-8B） | 1024：首轮 203 / 次轮 207（81.50%）；2048：首轮 206 / 次轮 211（83.07%） | 脚本自带 `import fcntl`（Windows 无法 import）、URL 写死、没有函数级接口 |
| IRCoT | `python runner.py nor_qa qwen3-8b aqua predict ...` | AQuA 使用 `nor_qa` 四示例入口；插件读取完整预测 | SiliconFlow Qwen3-8B；检索数据集另需 Elasticsearch | 完整 254 题结果见 `ircot/RESULTS.md` | AQuA 没有外部检索语料，因此这是 IRCoT 模块的无检索对照，不等同于 HotPotQA 上的多轮检索实验 |

### 1.3 成本基线（254 题，每题生成 token）

| 方案 | 准确率 | 生成 token / 题 | 说明 |
|---|---:|---:|---|
| greedy CoT | 77.95% | 665 | 1 条路径 |
| IRCoT `nor_qa` | 83.46% | 未采集 | 1 条路径；AQuA 无检索 |
| SC@5 | 84.65% | 1,844 | |
| SC@10 | 85.83% | 3,834 | |
| SC@20 | 86.61% | 8,135 | |
| SC@40 | 87.40% | 16,732 | 当前最强基线 |
| Debate 2 轮 @1024 | 81.50% | 1,794 | 6 次调用 |
| Debate 2 轮 @2048 | 83.07% | 2,003 | 6 次调用 |

两个直接结论：

1. **在同等 token 预算下，SC 比 Debate 更划算**（1.8k token 时 SC@5 = 84.65%，Debate = 81.50%）。
   所以 harness 不应该「全量辩论」，而应该「SC 打底，只把少数分歧题升级给 debate」。
2. SC 从 5 条到 40 条，token 涨 9 倍只换来 2.75 个百分点。**中间有巨大的压缩空间**，
   这正是 verifier 与门控策略的价值所在，也是 harness 的核心论点。

---

## 2. 设计目标与边界

| 编号 | 目标 | 验收方式 |
|---|---|---|
| G1 | **只增不改**：不修改三位同学的模块代码，只做适配层 | `git diff main -- self-consistency/ verifier/ Multi-Agent-Debate/` 为空 |
| G2 | **无 GPU 也能跑通全链路**：replay / mock 后端 | 笔记本上 `python -m harness.run --policy p3 --backend replay` 出完整 summary |
| G3 | **可复现**：配置冻结 + sha256 校验 + 断点续跑 + 评分缓存 | 同一 config 重跑逐题一致；中断后重跑不重复调用 |
| G4 | **成本可计量**：每题每阶段的 token / 调用数 / 时延 | trace 里逐阶段可见，summary 汇总 |
| G5 | **策略可配置**：门控阈值、升级顺序、预算都写在 JSON 里 | 换 `configs/*.json` 即可跑新实验，不改代码 |
| G6 | **新模块可插**：第 4 个模块只写一个适配器即可接入 | 通过 `tests/test_plugin_conformance.py` |

**非目标**：不重写三个模块的算法，不做模型训练，不改数据集，不做 Web 界面。

### 2.1 服务器依赖：哪些必须，哪些不必

判断标准很简单：**只有「让模型真的生成 / 真的打分」这一步需要 GPU，其余全部可以在这台笔记本上完成。**

| 能力 | 需要 GPU 服务器 | 说明 |
|---|---|---|
| 契约、数据层、policy、trace、eval、CLI | 否 | 纯 Python |
| `replay` 后端（回放已存档的 `runs/`） | 否 | 254 题的真实路径已经在仓库里 |
| SC 的提示构造 / 答案解析 / 计票 | 否 | mock 后端即可测 |
| Debate 的 3×2 协议 / `FINAL:` 解析 / 多数 / 裁判 | 否 | mock 后端即可测 |
| Verifier 适配层 + 回退矩阵 | 否 | 它支持 `adapter=` 注入，自带 43 项测试且不加载权重 |
| **真实生成**（Qwen3-8B 采样 n 条 / debate 6 次调用） | **是** | vLLM + 显存 |
| **真实打分**（ThinkPRM-1.5B） | **是** | vLLM + 约 6 GiB |

**关键机会**：仓库里已存档的 SC@40 结果本身就是 **254 题 × 40 条真实路径（10,160 条）**，
这是一个现成的候选池。而 P2/P3 要回答的问题恰恰是「给定这些路径，选谁当答案」，
所以**除了给路径打分，整条级联逻辑都可以离线评估**。更进一步，门控的作用就是把打分范围压到分歧子集
（预计 30%~50% 的题 × 前 4 条路径），于是 ThinkPRM 的真实调用量远小于全量——
**编排策略本身就在降低服务器需求**。

**设计对策：作业文件式后端（`FileBatchBackend`）**（M1 实现），把 GPU 那部分变成一次性、可续跑、与网络无关的批处理：

```bash
# 1) 本地：把要跑的东西写成作业文件（只有提示与采样参数，不含答案）
python -m harness.plan --policy p3 --split test --jobs jobs/sc10.jsonl

# 2) 服务器：一次性执行，断点续跑，产出结果文件
python -m harness.remote.run_jobs --jobs jobs/sc10.jsonl --out runs/sc10.jsonl --weights <本地权重>

# 3) 本地：拉回结果，离线跑完整个级联与评测
python -m harness.run --backend file --responses runs/sc10.jsonl --policy p3 --out runs/p3
```

这样 harness 本体**零网络依赖**：开发、调试、单测、复现全部在本地；服务器只被用来跑一个
可中断、可复现的 batch，机时可预估（一次生成 + 一次打分），不需要长期挂着服务，也不需要开发过程中连着它。

---

## 3. 总体架构

```
AQuA dev / test
      │  datasets/aqua.py  （统一 id、选项归一化、sha256 校验）
      ▼
  Question ──────────────► Runner（逐题执行 + 断点续跑 + 预算）
                              │  ▲
                   policy.json│  │  Trace 记录器
                              ▼  │
        ┌─────────────────────┴──────────────┐
        │            Stage 级联               │
        │  sc@n → [门控] → verify → [门控] →  │
        │        → debate → [裁判] → 输出     │
        └───┬───────────┬────────────┬───────┘
            ▼           ▼            ▼
      Reasoner 插件   Scorer 插件   Debater 插件   （+ 第 4 模块插槽）
      self_consistency  verifier    debate
            │           │            │
            └──────► Backend 抽象层 ◄─┘
              openai_compat / vllm_offline / replay / mock
                              │
                              ▼
                  traces/*.jsonl + summary.json
                              │
                              ▼
                  eval.py：准确率 / 成本 / Pareto / 阶段归因
```

### 目录结构

```
harness/
├── README.md                  # 本文档
├── __init__.py
├── contracts.py               # Question / Path / StageOutcome / HarnessResult / 各 Protocol
├── backends/
│   ├── __init__.py            # get_backend(cfg)
│   ├── openai_compat.py       # 复用 debate 用的 /v1/chat/completions
│   ├── vllm_offline.py        # 对齐 SC 的 vLLM 采样（仅 Linux/GPU）
│   ├── replay.py              # 从既有 runs/ 回放，无 GPU 开发与回归
│   └── mock.py                # 单测用确定性后端
├── plugins/
│   ├── self_consistency.py    # 复用 SC 的提示构造与 parser
│   ├── verifier.py            # 包装 verifier.Verifier（sys.path 注入 + 懒加载 + 回退）
│   ├── debate.py              # 复刻 3 角色 × 2 轮协议
│   └── retrieval.py           # 第 4 个模块插槽（先给 NullRetriever）
├── policy.py                  # 级联、门控、回退、预算
├── runner.py                  # 单题/全量执行、续跑、并发
├── trace.py                   # 逐题轨迹 + manifest + summary
├── eval.py                    # 准确率 / 成本 / Pareto / 逐阶段归因
├── datasets/aqua.py           # 统一数据层
├── configs/                   # p0_greedy.json / p1_sc10.json / p3_cascade.json / ...
└── tests/
```

---

## 4. 统一契约（关键，先定死再写代码）

三个模块各说各话，Harness 必须先定一套公共词汇。**直接沿用 Verifier 的字段名**，
这样它的 `verify(question, paths)` 和 `python -m verifier verify --input candidates.jsonl` 都能零改动吃我们的数据。

```python
# harness/contracts.py
from dataclasses import dataclass, field
from typing import Protocol

@dataclass(frozen=True)
class Question:
    id: str                              # "aqua_test_0123"（行号，稳定不变）
    text: str
    options: dict[str, str] | None       # {"A": "21", "B": "30", ...}，已剥掉 "A)" 前缀
    gold: str | None = None              # 只在 eval 层使用，绝不进入 prompt 或 verifier

@dataclass
class Path:
    path_id: str                         # "sc:n7" / "debate:r2:role1" / "ircot:..."
    prompt_id: str                       # 生成它的提示模板版本，如 "sc_4shot_t14"
    reasoning: str                       # 完整思维链原文
    answer: str | None                   # 规范化后的选项字母；解析失败为 None
    stage: str = ""                      # 产出它的阶段
    meta: dict = field(default_factory=dict)   # tokens / latency / temperature / seed

@dataclass
class StageOutcome:
    stage: str
    ok: bool
    paths: list[Path] = field(default_factory=list)
    answer: str | None = None
    confidence: dict = field(default_factory=dict)   # 各阶段自定义，见下
    tokens: dict = field(default_factory=dict)       # {prompt, completion, total}
    calls: int = 0
    latency_ms: int = 0
    status: str = "ok"      # ok | no_valid_path | parse_failed | tie | budget_exceeded | error
    errors: list[str] = field(default_factory=list)

@dataclass
class HarnessResult:
    id: str
    answer: str | None
    source: str                          # 最终答案来自哪个阶段
    stages: list[StageOutcome]
    fallbacks: list[str]                 # ["verifier:no_valid_path → sc10"] 这类记录
    total_tokens: int
    total_calls: int
    elapsed_ms: int
```

插件接口：语义上一共四类角色（Reasoner / Scorer / Debater / Retriever），
实现上收敛成**一个方法**，Runner 只认 `use` 与 `run()`：

```python
class Plugin(Protocol):
    name: str      # "self_consistency" / "verifier" / "debate" / "retrieval"
    kind: str      # reasoner | scorer | debater | retriever
    def run(self, question: Question, params: dict, ctx) -> StageOutcome: ...
```

Runner 在 `params` 里注入两样东西：`paths`（上一步产出的候选路径）和
`context`（检索阶段产出的外部知识片段）。新增模块只需实现这一个方法。

**数据层归一化**（AQuA 原始 jsonl 的 `options` 是 `["A)21", ...]`，Verifier 要的是 dict）：

```python
def to_verifier_question(q: Question) -> dict:
    return {"id": q.id, "question": q.text, "options": q.options}
```

这一步不做，Verifier 的 `format_question` 会把选项拼错，ThinkPRM 打分直接失真——属于必须在 M0 就锁死的细节。

---

## 5. 三个模块怎么接（逐个说清坑）

### 5.1 Self-Consistency → `Reasoner`

- **复用**：`sys.path` 注入 `self-consistency/`，`from self_consistency.parser import TargetChoiceParser`、
  `from self_consistency.generate import make_prompt`（该模块顶层只有标准库，`import torch` 在 `worker()` 内部，可安全导入）。
- **生成**：不调用它的 `generate.py`（它绑死 run 目录、双卡分片、`fcntl`），而是在 harness 里按同样的采样参数
  调 backend，每题采样 `n` 条。
- **对齐**：提示词、示例（Table-14 的 4 组）、`enable_thinking=False`、`stop=["\nQ:"]` 全部照抄，
  `prompt_id="sc_4shot_t14"`；这样结果与已存档的 87.40% 可比。
- **投票**：harness 自己实现（等权计数 + 并列标记），不引入 Verifier 的加权投票，保持「纯 SC」基线干净。

### 5.2 Verifier → `Scorer`

- **接入**：`sys.path.insert(0, repo/"verifier")`，`from verifier import Verifier`。
  该包 `__init__` 明确不加载权重，构造 `Verifier(config)` 是安全的。
- **懒加载 / 释放**：只在真正需要评分时 `load()`，阶段结束后 `unload()`——因为 SC 和 debate 要抢同一块显存。
- **失败语义**（按他们的设计文档）：
  - `status="no_valid_path"` → **不当作答案**，回退到 SC 结果并写 `fallbacks`；
  - 单条路径 `status="invalid_score"` → 只用有效路径参与加权，记录失败数；
  - 抛异常（权重缺失 / 显存不足）→ 标记 `degraded=verifier_unavailable`，继续往下走，不中断整批。
- **无 GPU 时**：`Verifier(config, adapter=FakeAdapter(...))` 注入确定性模拟评分，或用 `replay` 读他们已产出的
  jsonl 缓存。**这是 G2 能成立的关键**，也是我在没有显卡时能先把 P2/P3 跑通、再由你在服务器上一键换真实评分的原因。

### 5.3 Multi-Agent Debate → `Debater`

- **不能直接 import**：`run_test_both.py` 顶层 `import fcntl`（Windows 没有），目录名带连字符也不能作为包导入。
- **做法**：把它的协议常量（3 个角色提示、`INSTRUCTION`、`REVIEW`、`FINAL: X` 解析、540 字节摘录）复刻进
  `plugins/debate.py`，**在文件头写明来源与 commit**，并加一条 golden test：用已存档的 `item_*.json` 校验提示拼接一致。
- **改动点**：URL 与 `generate()` 换成 backend；其余（角色顺序、轮次、多数规则「至少 2 票」）保持原样，
  否则 81.50% / 83.07% 这两个数就不可比了。
- **输出**：把最后一轮三份回答封装成 `Path`，交给下游裁判或直接投票。

### 5.4 第 4 个模块 → 插槽（现在先留空）

`Retriever` 协议 + 一个 `NullRetriever`（返回空列表，管线照常跑）。负责第 4 个模块的同学交付后只需要：

1. 写 `plugins/<name>.py`，实现 `Reasoner` 或 `Scorer`；
2. 在 `configs/` 里加一个 stage；
3. 通过 `test_plugin_conformance.py` 的 5 项检查（id 唯一、答案归一化、失败状态、token 记账、同一 seed 可复现）。

**关于「检索增强」的提醒**：AQuA 是纯算术选择题，没有外部知识语料，直接照搬 IRCoT 会变成「检索了个寂寞」。
如果第 4 位同学做的就是检索，建议落地成**相似题 / 解题模板检索**：用 dev 集 254 条带 `rationale` 的题建索引
（BM25 或 embedding），按题目相似度取 k 条，动态替换 SC 固定的 4-shot 示例。
这样既符合 IRCoT「检索 → 推理 → 再检索」的骨架，又对 AQuA 真的有用。
**红线**：索引只能用 dev，绝不能用 test 的 `rationale`，否则是数据泄漏，报告里会被扣分。

---

## 6. 编排策略（本模块的核心贡献）

### 6.1 预设策略阶梯

| 编号 | 策略 | 阶段 | 定位 |
|---|---|---|---|
| P0 | 单路径 CoT | greedy | 下界 / 成本基准 |
| P1 | 纯 SC | sc@n + 投票 | 复现基线（77.95 → 87.40） |
| P2 | 静态验证 | sc@10 → verify 全部路径 → 加权投票 | 不加门控的对照 |
| P3 | **自适应级联** | sc@10 → 分歧门控 → verify 前 k 条 → 低置信门控 → 输出 | 主推方案 |
| P4 | **升级 + 裁判** | P3 → 低置信 → debate → 无多数 → verifier 当裁判 | 完整系统 |
| P5 | 接入第 4 模块 | 在 P3/P4 的生成阶段替换或前置检索 | 融合实验 |

P3 相对 P1 的预期：**准确率不降（目标 ≥ 87%），token 降到 SC@10 量级（≈3.8k/题）**，
即用 1/4 的 token 保住 87% 的准确率。这是报告里最有说服力的一张图（准确率 vs 每题 token 的帕累托前沿）。

### 6.2 门控与回退

策略全部写在 JSON 里，`policy.py` 只负责解释：

```json
{
  "name": "p3_cascade",
  "steps": [
    {"id": "sc10",   "use": "self_consistency", "n": 10},
    {"id": "verify", "use": "verifier", "when": "disagree", "top_k": 4},
    {"id": "debate", "use": "debate",   "when": "low_confidence", "rounds": 2},
    {"id": "judge",  "use": "verifier", "when": "debate_no_majority"}
  ],
  "gates": {
    "disagree":       {"top1_share_lt": 0.9},
    "low_confidence": {"margin_lt": 0.5, "max_path_score_lt": 0.75},
    "accept":         {"margin_gte": 0.5, "max_path_score_gte": 0.75}
  },
  "budget": {"max_tokens_per_question": 60000, "max_calls_per_question": 20},
  "fallback": "last_best"
}
```

执行逻辑（伪代码）：

```python
for step in policy.steps:
    if step.when and not gate_passed(step.when, state):   # 门控跳过
        record_skip(step); continue
    if over_budget(state): record("budget_exceeded"); break
    try:
        outcome = plugin.run(question, state.paths)
    except Exception as e:                  # 任何插件故障都不许炸整批
        record_degraded(step, e); continue
    state.merge(outcome)
    if outcome.ok and accepted(outcome, policy):  # 高置信，提前收敛
        record("early_accept", step); break
final = state.best_answer(policy.fallback)   # 回退链
```

**回退矩阵**（这一节就是 Verifier 作者点名要 Harness 补的部分）：

| 故障 | 检测方式 | 动作 | 记录字段 |
|---|---|---|---|
| SC 全部解析失败 | `counts` 为空 | 降级为单条 greedy 重试一次；仍失败则答案 None | `fallback=sc_parse_empty` |
| 投票并列 | 票数最高者不唯一 | 交给 verifier / debate；若都没有则取最早样本 | `tie=true` |
| verifier `no_valid_path` | `status` | 用 SC 多数票答案 | `fallback=verifier_empty` |
| verifier 部分路径失败 | `path_scores[].status` | 只用有效路径加权 | `n_invalid` |
| verifier 不可用（权重/显存） | 异常 | 跳过验证阶段，继续 | `degraded=verifier_unavailable` |
| debate 无多数 | `final_vote is None`（现有 23/19 题） | 用 verifier 当裁判；仍无则用 P3 结果 | `fallback=debate_no_majority` |
| 超预算 | token / 调用计数 | 截断后续阶段 | `budget_exceeded` |
| 后端超时 / 5xx | 重试 3 次后抛 | 降级到上一阶段答案 | `retries=n` |

### 6.3 阈值校准（方法论要求）

`sc_accept_top1_share`、`margin`、`max_path_score` 三个阈值**只能在 dev 集（254 题）上扫**，
test 集只跑最终确定的 1～3 组配置。否则 254 题上「调参调到 88%」是过拟合，报告里站不住。

建议画：横轴阈值、纵轴 dev 准确率 + 验证触发率，选拐点。

### 6.4 并发与预算

- 单题内部阶段串行（有依赖），**题间并发**（`ThreadPoolExecutor`，默认 8，HTTP 后端可调）。
- 每题设 token 与调用上限，防止 debate 在难题上无限升级。
- 断点续跑：trace 按 `id` 追加写，重跑时跳过已完成并校验 config 指纹（沿用三个模块已有的 sha256 习惯）。

---

## 7. 轨迹与可复现

每题一条 JSONL（`traces/<policy>/<id>.json` + 汇总 `summary.json`）：

```json
{
  "id": "aqua_test_0123",
  "policy": "p3_cascade",
  "stages": [
    {"stage": "sc10", "status": "ok", "answer": "D", "votes": {"D": 6, "B": 4},
     "confidence": {"top1_share": 0.6, "entropy": 0.97},
     "tokens": {"completion": 3810}, "calls": 10, "latency_ms": 41230},
    {"stage": "verify", "status": "ok", "answer": "D",
     "confidence": {"margin": 0.66, "max_path_score": 0.88}, "tokens": {"total": 1204}},
    {"stage": "debate", "status": "skipped", "reason": "gate:accepted_after_verify"}
  ],
  "final": {"answer": "D", "source": "verify"},
  "fallbacks": [],
  "total_tokens": 5014
}
```

运行级 `manifest.json`：数据 sha256、模型名与版本、各模块 commit、policy 全文、Python/vLLM/transformers 版本、
随机种子。**报告里的每个数字都应该能从这个 manifest 复现出来。**

---

## 8. 实验矩阵与指标

| 编号 | 实验 | 目的 |
|---|---|---|
| E0 | greedy / SC@{5,10,20,40} | 复现基线，确认与存档结果一致（回归测试） |
| E1 | P2 静态全量验证 | verifier 单独带来的增益 |
| E2 | P3 自适应级联（扫阈值） | 主结果：准确率—成本帕累托 |
| E3 | P4 升级 + 裁判 | debate 与 verifier 的协同增益 |
| E4 | 消融：只 debate / 只 verifier / 无门控 | 证明「编排」本身有价值 |
| E5 | P5 第 4 模块 | 融合实验 |
| E6 | 难度分层 | 按 SC 票数分布分 easy/medium/hard，看收益来自哪一层 |

指标：

- **准确率**（254 题，1 题 = 0.39pt，需报告 95% 置信区间）；
- **成本**：生成 token/题、总 token、verifier 调用率、debate 升级率、墙钟时间；
- **阶段归因**：每个阶段「改对 / 改错」的题数（沿用 SC `score.py` 里 `greedy_wrong_to_correct` 的思路，扩展到逐阶段）；
- **门控有效性**：被跳过的题里有多少本来就不需要验证（用全量验证结果做 oracle 对照）；
- **失败分布**：解析失败、并列、截断、`no_valid_path`。

统计上，254 题上两个方案差 3 题以内没有说服力，主结论要用 **McNemar 配对检验**，报告里如实写。

---

## 9. 里程碑

| 阶段 | 内容 | 验收 |
|---|---|---|
| **M0**（1 周）✅ 已完成 | `contracts.py` + 数据层 + 回放 + trace + eval；回放已存档 runs 复现 P0/P1 | `python -m unittest discover -s harness/tests -t .` 全部通过，且 198/218/222/207/211 与原模块公布的数字逐一吻合 |
| **M1** ✅ 已完成 | SC 插件支持 archive / candidates / live 三种来源 | 218/222 回放与存档一致；live 后端保留给 GPU 环境 |
| **M2** ✅ 已完成 | Verifier 适配器 + 门控 P2/P3 | 真实 ThinkPRM n10/n40 评分与级联结果已存档 |
| **M3** ✅ 已完成 | Debate 插件 + 裁判 P4/P8 | 裁判 +6 题，`p=0.031` |
| **M4** ✅ 已完成 | 第 4 模块接入 + 全量对比 + 归因表 | IRCoT AQuA 254 题评测已归档 |
| **M5** ✅ 已完成 | README、manifest、测试说明、复现命令 | 根目录同步提供项目总览 |

M0 是硬门槛：**先把「不调模型也能复现已有结果」做出来**，后面每一步才有对照。
即使 M2 之后真实 verifier 因显卡问题跑不起来，M0/M1/M3 的结果也足以支撑一份完整报告（并在局限性里写明）。

---

## 10. 风险

| 风险 | 影响 | 对策 |
|---|---|---|
| ThinkPRM 在部分共享 GPU 上仍可能受显存限制 | 影响 live 验证 | 回放产物已固定；live 前先在目标机检查 `max_model_len` 与可用显存 |
| 只有 254 道测试题，1 题 = 0.39pt | 小提升不显著 | 配对检验 + 置信区间 + 难度分层，不吹单个数字 |
| 三个模块解析规则不同（`TargetChoiceParser` vs `FINAL: X` vs verifier 的 `answer` 字段） | 答案对不齐 | harness 统一归一化层 + 交叉一致性测试 |
| 成本：SC@40 已是 4.25M token | 全量重跑很贵 | 一切先 replay；真实调用只跑必要配置；缓存复用 |
| IRCoT 在 AQuA 上没有外部语料 | 不能把 AQuA 结果解释为检索增益 | 明确标注为 `nor_qa` 无检索对照；检索结论需在 HotpotQA/2Wiki/MuSiQue 上另测 |

---

## 11. 交付决策

1. Harness 以 `harness/` 独立包交付，统一入口是 `python -m harness`。
2. 主实验全部保留逐题轨迹与 manifest；无 GPU 时优先回放，GPU 仅用于补充 live 一致性检查。
3. IRCoT 在 AQuA 上使用 `nor_qa`，只回答“同提示词下模块预测质量”；多轮检索效果不在此结果中外推。
4. 当前结果按 254 道 AQuA test 的固定分母报告，不以 dev 集重新校准后替代 test。

---

## 12. 当前实现状态（M0–M5 已完成，无 GPU 可复现）

### 12.1 代码

```
harness/
├── contracts.py            # Question / Path / StageOutcome / HarnessResult / vote
├── layout.py               # 仓库路径、sha256、git commit
├── datasets/aqua.py        # AQuA 归一化（选项列表 → dict）
├── policy.py               # Step / Policy / gate_ok（声明式门控）
├── runner.py               # 执行、预算、门控、回退、续跑
├── trace.py                # traces.jsonl + manifest.json + summary.json
├── eval.py                 # 准确率 / 成本 / 逐阶段归因 / McNemar
├── cli.py                  # python -m harness {run,demo,agent,ui,eval,compare,policies}
├── ui.py                   # 终端前端：题目输入、路由切换、彩色结果面板
├── backends/__init__.py    # OpenAI 兼容后端 + MockBackend
├── plugins/
│   ├── self_consistency.py # archive（答案）/ candidates（含原文）/ live 三种来源
│   ├── debate.py           # 3×2 协议复刻 + archive / live
│   ├── agent.py            # 自由输入 Agent + Qwen3 推理轨迹
│   ├── verifier.py         # library（真机）/ predictions（回放真实分数）/ mock
│   ├── ircot.py            # 第 4 个模块：读 IRCoT 产出的 prediction JSON
│   ├── vote.py             # 集成：路径级合并 / 来源级加权投票（含平票规则）
│   ├── retrieval.py        # 通用检索插槽（NullRetriever）
│   ├── external.py         # 外部插件加载器：任意模块零改码接入
│   └── __init__.py         # 插件注册表
├── tools/
│   ├── analyze_sources.py  # 多来源对照：分歧率、谁在分歧时更常对、oracle 上限
│   ├── export_verifier_inputs.py  # 候选 → verifier 能吃的 JSONL
│   └── pull_update.ps1     # 备份 + fetch + 按目录推荐最新分支
├── configs/                # p0–p17 共 24 套策略
└── tests/                  # 84 项测试，含基线复现与真实产物回放的硬断言
```

### 12.2 跑起来

```bash
python -m harness policies                      # 看内置策略
python -m harness run --policy harness/configs/p1_sc10.json
python -m harness demo  --policy harness/configs/p3_cascade.json --question 114
python -m harness agent                           # 输入新问题，展示模型思维链
python -m harness ui                              # 彩色终端前端 + 路由切换
python -m harness compare --a harness/runs/p1_sc40 --b harness/runs/p3_cascade
python -m harness.tools.analyze_sources         # 四来源对照 + oracle 上限
python -m unittest discover -s harness/tests -t .     # 84 项，约 3 秒
```

测试怎么设计、每个测试证明什么、目标机器还需复核哪些 live 路径，见 [TESTING.md](TESTING.md)。

交互式 Agent 使用 `p14_agent_live` 配置调用 Qwen3-8B。启动后输入问题，再逐个输入选项；直接回车开始推理。开放题可以跳过选项。

```text
问题> 一个长方形长 8 厘米、宽 5 厘米，面积是多少？
选项 A> A) 13 平方厘米
选项 B> B) 26 平方厘米
选项 C> C) 40 平方厘米
选项 D>
```

程序会打印 `【模型思维链】`、`【模型最终回复】` 和结构化 `最终答案`。后端配置从被忽略的 `ircot/.env` 自动读取，也支持 shell 环境变量覆盖。模型思维链由 Qwen 生成，可能包含错误，不应视为经过验证的解题证明。

`python -m harness ui` 是推荐的统一终端入口。启动后显示 11 条路由：前 4 条为在线 Agent、Self-Consistency、自适应级联和 Multi-Agent Debate；后 7 条为 Greedy、SC、Verifier、级联、Debate、IRCoT 与多来源融合的固定题库回放。输入 `/route N` 即时切换，`/routes` 查看路由表，`/help` 查看命令。在线路由接受任意 prompt，选择题路由至少输入两个选项；回放路由接受 AQuA test 题号。

也可以用参数直接启动某个路由：

```bash
python -m harness ui --route 2 --ask "13 × 17 等于多少？" \
  --option "A) 211" --option "B) 220" \
  --option "C) 221" --option "D) 222"

python -m harness ui --route 8 --question 114
```

### 12.3 复现结果（254 题，AQuA test）

| 策略 | harness 结果 | 原模块公布 | 是否吻合 |
|---|---:|---:|---|
| `p0_greedy` | 198（77.95%） | 77.95% | ✅ |
| `p1_sc10` | 218（85.83%） | 85.83% | ✅ |
| `p1_sc40` | 222（87.40%） | 87.40% | ✅ |
| `p4_debate_1024` | 207（81.50%） | 81.50% | ✅ |
| `p4_debate_2048` | 211（83.07%） | 83.07% | ✅ |
| `p6_ircot` | 212（83.46%） | 83.46% | ✅ 完整 254 题；AQuA 无检索对照 |
| `p2_verify` | 218 | — | mock 验证器，仅管线连通 |
| `p3_cascade` | 223（87.80%） | — | mock 验证器，仅供参考 |
| `p5_retrieval_slot` | 218 | — | 插槽连通（召回为空） |
| `p1_sc_candidates` | 218（85.83%） | 85.83% | ✅ 真实候选原文；逐题与存档一致 |
| `p1_sc40_candidates` | 222（87.40%） | 87.40% | ✅ token 4,249,833 也对得上 |
| **`p2_verify_real`** | **220（86.61%）** | 86.61% | ✅ ThinkPRM 真实评分，全量验证 |
| **`p3_cascade_real`** | **221（87.01%）** | — | ✅ 真实评分 + 自适应门控（推荐方案） |
| **`p7_budget_cascade`** | **221（87.01%）** | — | ✅ 低置信题升级到 SC@40 |
| **`p8_debate_referee`** | **217（85.43%）** | 83.07% | ✅ 辩论 + 验证器裁判（仅无多数时介入，+6 题，p=0.031） |
| **`p9_debate_verify_all`** | **217（85.43%）** | — | ✅ 辩论 + 全量验证（更贵，无额外收益） |
| **`p10_sc_ircot_ensemble`** | **220（86.61%）** | — | ✅ SC@10 + IRCoT 路径级合并计票 |
| **`p11_escalate_ircot`** | **219（86.22%）** | — | ✅ 分歧题升级到 IRCoT（只调用 43 题） |
| **`p12_hetero_ensemble`** | **223（87.80%）** | — | ✅ 三来源加权（SC@40 锚），全场最高但最贵 |
| **`p13_hetero_light`** | **223（87.80%）** | — | ✅ 三来源等权，与 p12 同分但只需 8,293 token/题 |

**逐阶段归因**（`p3_cascade`）：

- `sc10`：254 题全部进入，249 题给出答案（5 题投票并列，按弃权计错）；
- `verify`：只跑 **49** 题（**跳过 205 题，80.7%**）——门控真正省掉了八成的验证调用；
- `debate`：49 题升级，37 题形成多数，其中**改对 4 题、改错 3 题**；
- `judge`：12 题辩论无多数，verifier 当裁判给出 7 题答案，改对 1 题。

与 SC@10 相比：净 +5 题（8 题改对、3 题改错），McNemar 精确检验 `p = 0.23`——**方向对，但 254 题上不显著**，报告里必须这么写。

### 12.4 一次完整的决策轨迹（真实运行输出）

```
题号 aqua_test_0114    gold=D

阶段        状态            答案   关键指标                                  token  调用
------------------------------------------------------------------------------------
sc10      ok              D     counts={D:6,E:4} top1_share=0.60               0    10
verify    no_valid_path   None  !所有路径都缺推理原文，无法评分                       0     0
debate    ok              None  counts={B:1,D:1,E:1} top1_share=0.33         5,096     3
judge     no_valid_path   None  !所有路径都缺推理原文，无法评分                       0     0
------------------------------------------------------------------------------------
最终答案 D（来自 sc10）   gold=D   ✓ 正确
回退记录：verify:no_valid_path → 保留 sc10 的答案；judge:no_valid_path → 保留 sc10 的答案
```

这张表就是 Verifier 作者在文档里要求「由 Harness 负责回退」的那件事，现在它真的发生了并且被记录下来了。

### 12.5 结果解读（2026-12-07，四类模块全部到位后）

**结论一：ThinkPRM 在 AQuA 上没有带来「重排」收益。**
n10 上 `weighted_voting` = 220、`majority_voting` = 220、`best_of_n` = 218；
n40 上三者都是 222。验证器给每条路径打了分，但没有改变答案分布。
我们相对 SC@10（218）多出的 2 题，主要来自**并列不再弃权**，而不是验证器的判断力。

**结论二：验证器真正的价值是「置信度」，不是「重排」。**
它与多数投票只差在 8 道题上（改对 3、改错 1）；但它给出的 `max_path_score` 有强区分度：

| 分组 | 题数 | 验证器准确率 | SC 准确率 |
|---|---:|---:|---:|
| `max_path_score ≥ 0.9` | 242 | 89.3% | 88.4% |
| `max_path_score < 0.9` | 12 | 33.3% | 33.3% |

那 12 道题就是「两个方法都做不对」的难题——正好是应该升级算力的对象。

**结论三：门控要用 `max_path_score`，不能用 `margin`。**
ThinkPRM 输出近似二值（224/254 的 margin 恒为 1.0），`margin_lt 0.5` 这类门控几乎永不触发；
改用 `max_path_score_lt 0.9` 才精确命中那 12 道题。

**结论四：自适应门控把成本压到 SC@40 的一半，只少 1 题。**

| 策略 | 准确率 | token/题 | 相对 SC@40 |
|---|---:|---:|---|
| SC@10（基线） | 85.83% | 3,834（生成） | — |
| SC@40（当前最强） | 87.40% | 16,732（生成） | 100% |
| 全量验证 `p2_verify_real` | 86.61% | 19,248 | 更贵，还更差 |
| **自适应级联 `p3_cascade_real`** | **87.01%** | **8,245** | **约 49%，少 1 题** |
| 低置信升级 `p7_budget_cascade` | 87.01% | 9,773 | 约 58% |

> 注：SC@10/SC@40 的 token 是**生成** token（原 run 只统计输出）；p2/p3 的 token 含验证器与辩论的
> prompt+completion，两者口径不同，报告里要写清楚。

**统计上不显著**：p3 相对 SC@10 净 +3 题（2 丢 5 得，McNemar `p=0.45`），相对 SC@40 少 1 题（`p=1.0`）。
254 题里 1 题就是 0.39 个百分点，别把小差距说成提升。

**结论五（2026-12-06 新）：辩论 + 验证器裁判是全项目唯一统计显著的协同收益。**

| 策略 | 准确率 | token/题 | 说明 |
|---|---:|---:|---|
| `p4_debate_2048`（纯多数投票） | 211（83.07%） | 4,459 | 19 题没有多数 |
| **`p8_debate_referee`（只在无多数时裁判）** | **217（85.43%）** | **4,926** | +6 题，`p=0.031` |
| `p9_debate_verify_all`（全部路径都验证） | 217（85.43%） | 8,874 | 无额外收益，成本接近翻倍 |

- 19 道无多数的题里，裁判给出 9 个答案：**答对 6、答错 3**，另 10 道三份回答全部无效；
- **裁判从未把原本正确的多数票改错**（broke = 0），所以是纯增益；
- 成本只增加约 400 token/题（+9%），因为只在 19 道题上调用验证器。

```bash
python -m harness run --policy harness/configs/p8_debate_referee.json
python -m harness compare --a harness/runs/p4_debate_2048 --b harness/runs/p8_debate_referee
```

> **两批评分都得到 217**，结果稳健：
> - v1：`max_new_tokens=1024`，762 条路径里 309 条截断（40.5%）；
> - v2：`max_new_tokens=2048`，**81 条截断（10.6%）**，已接近 verifier 同学在 A10 上的 8.47%。
>
> 两批的裁判结论完全一致（+6 题、`p=0.031`、broke=0），说明增益不是截断造成的假象。
> 评分是在**共享 4090（仅剩 7.4 GB 显存）** 上跑的，`max_model_len` 只能压到 8192。

**结论六（2026-12-07 新）：异质来源集成——不用 PRM 也能追平级联。**

SC、IRCoT、辩论三种来源的提示格式与解码策略都不同，错误相关性明显低于 SC 内部的多次采样。
把每个来源的多数答案各投一票（`vote` 插件 `mode="source"`）：

| 组合 | 准确率 | token/题 | 需要 PRM |
|---|---:|---:|---|
| SC@10 单独 | 218 | 3,834 | 否 |
| SC@40 单独 | 222 | 16,732 | 否 |
| **SC@10 + IRCoT + 辩论（等权，`p13`）** | **223** | **8,293** | **否** |
| SC@40 + IRCoT + 辩论（10:2:1，`p12`） | 223 | 21,190 | 否 |
| 自适应级联（`p3_cascade_real`） | 221 | 8,245 | 是 |

同一份 8k token 预算，**纯投票的集成（223）比带 ThinkPRM 的级联（221）还高 2 题**，
说明在 AQuA 上「换一种来源」比「给路径打分」更有效。

> 口径提示：`p13` 的 223 含 6 道平票题回退到上一阶段答案（其中 2 道答对）；严格弃权是 221。
> 平票规则由 `vote.ties` 控制（`abstain` / `first` / 指定阶段）。

**分歧结构与上限**（`python -m harness.tools.analyze_sources`）：

| 对比 | 一致率 | 分歧题 | 左边对 | 右边对 |
|---|---:|---:|---:|---:|
| SC@10 vs SC@40 | 96.85% | 8 | 0 | 4 |
| SC@10 vs IRCoT | 88.58% | 29 | 13 | 7 |
| SC@10 vs Debate | 87.01% | 33 | 16 | 9 |
| IRCoT vs Debate | 86.22% | 35 | 12 | 11 |

**Oracle 上限 228/254（89.76%）**：四个来源里至少一个答对的题数。最好的单一来源是 222，
所以即便有完美选择器也只能再拿 6 题——AQuA 上「换编排」的空间已接近饱和，瓶颈在模型本身。

**仍然存在的限制**：

1. 评测只有 254 题，且 AQuA 本身偏算术，验证器的过程监督优势难以发挥；
2. 12 道最难的题上两种方法都只有 33%，真正的瓶颈是模型能力而不是编排；
3. 辩论候选的评分在 v2 仍有 10.6% 截断（v1 是 40.5%），两批结论一致，但绝对值仍可能有小幅偏差；
4. IRCoT 的来源没有逐题 token，涉及它的策略成本列只统计了其它来源。

---

## 13. IRCoT 模块接入

IRCoT 已作为内置 reasoner 插件接入，使用 `nor_qa` 的 AQuA 四示例配置。AQuA 没有外部知识语料，因此这里测的是该模块的无检索推理能力；HotpotQA、2WikiMultiHopQA、MuSiQue 的多轮检索实验仍应使用 IRCoT 自身的 Elasticsearch 配置。

```bash
# 1) 在 ircot/ 目录生成配置并跑 254 题
python runner.py nor_qa qwen3-8b aqua write --prompt_set 1
python runner.py nor_qa qwen3-8b aqua predict --prompt_set 1 --eval_test

# 2) 生成独立评测报告
python evaluate_aqua.py \
  predictions/nor_qa_qwen3_8b_aqua____prompt_set_1/prediction__aqua_to_aqua__test_subsampled.json \
  --output results/aqua_test254/eval.json

# 3) Harness 回放同一份预测
python -m harness run --policy harness/configs/p6_ircot.json
```

`p6_ircot` 默认读取已归档的 `ircot/results/aqua_test254/predictions.json`，按题号尾数映射到统一数据层；答案解析复用 `ircot/metrics/aqua_choice.py`，避免两套正则口径。新跑实验时也可把 source 改成 `ircot/predictions/` 目录，插件会选择最新的 `prediction__*.json`。

### 13.1 AQuA 结果与口径

| 指标 | 结果 |
|---|---:|
| 正确题数 | **212 / 254（83.46%）** |
| 成功解析选项 | 245 / 254（96.46%） |
| 明确选错 | 33 |
| 无显式选项 / 生成截断 | 9（不猜答案，计错） |
| 缺题 | 0 |

与同项目基线对比：greedy CoT 77.95%（198）→ **IRCoT `nor_qa` 83.46%（212）** → SC@10 85.83% → SC@40 87.40%。
单路径下 IRCoT 比 greedy 高 14 题，差距来自**提示格式**（`nor_qa` 的四示例写法）而不是检索——
AQuA 没有可检索语料，这条流水线里根本没有检索调用。

### 13.2 知识密集型数据集上的检索结果

`ircot_qa` + BM25 top-2 + 2 distractors，各 500 题（`ircot/results/`）：

| 数据集 | EM | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| HotpotQA | 0.300 | 0.402 | 0.403 | 0.547 |
| 2WikiMultiHopQA | 0.254 | 0.334 | 0.310 | 0.567 |
| MuSiQue | 0.044 | 0.092 | — | — |

这三组才是「检索增强多跳推理」的实际证据：MuSiQue 的 EM 只有 4.4%，
说明多跳检索对 8B 模型仍是明显短板，也是报告里最该展开分析的负结果。

### 13.3 一致性检查清单

1. prediction 的 254 个题号必须完整覆盖 AQuA test；
2. 返回的答案必须是 A–E 或显式解析失败，不能猜测；
3. 失败时返回 `ok=False` + `status`，Runner 保留上一阶段答案；
4. 独立评测脚本与 Harness 的 `correct` 必须一致；
5. AQuA 结果只能解释为无检索对照，不能外推为 IRCoT 检索增益。

---

## 14. 真实产物回放

当前策略直接读取已归档的真实产物；更换数据源时只需改 policy，不需要动 Harness 执行器。

| 产物 | 数据源写法 | 解锁什么 |
|---|---|---|
| `self-consistency/exports/sc_test_n10_candidates.jsonl` | `{"source": {"kind": "candidates", "path": ...}}` | SC 从「答案级」升级到「过程级」：有推理原文，可送 verifier、可预演切分、可算逐题成本 |
| `verifier/exports/predictions_*.jsonl` | `{"kind": "predictions", "path": ...}` | 用 ThinkPRM **真实分数**跑 P2/P3，无 GPU 也能复现准确率 |
| IRCoT prediction | `{"source": {"kind": "predictions", "path": "ircot/results/aqua_test254/predictions.json"}}` | 完整 AQuA 254 题预测回放；也可改指 `ircot/predictions/` 或 external 插件 |

```bash
# 1) 交叉校验：候选导出是否正确（结果必须等于 p1_sc10 的 218）
python -m harness run --policy harness/configs/p1_sc_candidates.json

# 2) 真实验证器增益（需要 predictions_sc10.jsonl）
python -m harness run --policy harness/configs/p2_verify_real.json

# 3) 完整级联（需要 SC 与辩论候选的真实评分）
python -m harness run --policy harness/configs/p3_cascade_real.json

# 4) IRCoT AQuA 预测
python -m harness run --policy harness/configs/p6_ircot.json
```

`p3_cascade_real` 里有两套 verifier 实例：`verifier_sc` 给 SC 候选打分，`verifier_debate`
给辩论候选打分。因为 `sources` 的默认语义是「配置名 = 插件类型」，所以用 `"plugin": "verifier"`
显式指定类型，配置名可以自由命名。

**验收顺序**（建议按这个跑）：

1. `p1_sc_candidates` 的 `correct` 必须等于 `p1_sc10` 的 218 —— 这是候选导出正确性的硬标准；
   **2026-12-05 已通过**：218 / 222 都与存档逐题一致，token 也对得上（973,926 / 4,249,833）。
2. `p2_verify_real` 的 `cost_known` 应为 `true`（真实评分带 token 统计）；
3. `p3_cascade_real` 里 `verify` 阶段的 `ran` 应该仍在 49 左右 —— 门控没被改坏；
4. 三个数出来后，报告里的「验证器增益」才第一次有了真实数字。

**第 4 个模块（IRCoT）**：`p6_ircot` 读归档的 `predictions.json`，其格式与模块
`runner.py nor_qa ... predict` 产出的 `prediction__*.json` 相同（`{qid: 文本}` 字典）。AQuA 没有外部检索语料，模块用的是 `nor_qa`
入口（与 SC 相同的 Table 14 四示例），所以这一行可以直接和 SC 对比；IRCoT 的多轮检索
仍适用于 HotpotQA / 2WikiMultiHopQA / MuSiQue。

---

## 附：与评分标准的对应

| 评分项 | 本模块的支撑材料 |
|---|---|
| 算法、理论、技术细节清晰（5 分） | §3 架构图、§4 契约、§6 门控伪代码与公式、§7 轨迹格式 |
| 实验、指标、结果分析（8 分） | §8 实验矩阵、帕累托曲线、逐阶段归因、McNemar 检验、§10 局限性 |
| 创新点（6 分） | 置信度驱动的级联编排（不是简单串三个模块），以及「准确率不降、成本降到 1/4」的量化结论 |
| BONUS：harness engineering | 插件协议、策略即配置、可复现 manifest、无 GPU 可回归、故障降级矩阵 |
