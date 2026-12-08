# 录屏指导（组长用）

> 评分标准对应：**内容条理清晰、算法与设计思路描述清晰（10 分）** + **创新点、针对问题本身的进一步分析与建模（6 分）**。
> 建议总时长 **18–22 分钟**。全程不需要 GPU，所有演示都在 3 秒内出结果。

---

## 0. 录屏前 30 分钟准备清单

### 0.1 环境

```bash
# 在仓库根目录
cd /data/HoT
git checkout harness-review          # 确认在 harness 分支上
python3 -m unittest discover -s harness/tests -t .     # 应当 84 项全过
```

终端设置（很重要，直接影响观感）：

| 项 | 建议 |
|---|---|
| 字号 | 16–18 pt，投屏/录屏后仍能看清 |
| 主题 | 深色或浅色都可以，但**别用透明背景** |
| 编码 | `export PYTHONIOENCODING=utf-8`（否则中文输出乱码） |
| 清屏 | 每段演示前 `clear`，避免上一段残留滚屏 |
| 窗口 | 终端占屏幕 2/3，右侧留文档或图表 |

### 0.2 提前跑好、避免现场等待

> ✅ **服务器 `/data/HoT` 上已经预生成好了**（7 个目录，6.3 MB）：
> `p1_sc10`、`p1_sc40`、`p4_debate_2048`、`p3_cascade_real`、`p8_debate_referee`、
> `p13_hetero_light`、`p6_ircot`。录屏当天不用再跑，直接演示即可。
>
> 如果这些目录被清理过（`git clean -fdx` 会删掉 `runs/`，它是 gitignore 的），
> 重跑下面这段即可，每条 0.2–0.3 秒。

```bash
export PYTHONIOENCODING=utf-8
for p in p1_sc10 p1_sc40 p4_debate_2048 p3_cascade_real p8_debate_referee p13_hetero_light p6_ircot; do
  python -m harness run --policy harness/configs/$p.json --out harness/runs/$p --quiet
done
```

录屏前 1 分钟的自检（三条，全部应当秒回）：

```bash
python -m harness policies | wc -l                                   # 20
python -m harness compare --a harness/runs/p4_debate_2048 \
                          --b harness/runs/p8_debate_referee | head -4  # b_only=6, p=0.03125
python -m unittest discover -s harness/tests -t . | tail -3          # 73 tests, OK, 0 skipped
```

### 0.3 绝不能出现在画面里的东西

- 服务器 IP / 端口 / 密码（终端提示符里如果有主机名，先改 PS1）；
- `_remote/`、`_backup/` 目录内容；
- 微信、浏览器标签页里的私人信息（关掉或换干净的桌面）。

### 0.4 需要提前截好的图

| 图 | 来源 | 用在哪 |
|---|---|---|
| Self-Consistency 示意图 | 论文 Figure 1 | 第 4 段 |
| Verifier 结构图 | 论文 Figure 1 | 第 5 段 |
| 辩论流程示意图 | 论文 Figure 2 | 第 6 段 |
| IRCoT 流程图 | 论文 Figure 1 | 第 7 段 |
| 准确率-成本帕累托图 | 见第 9 段，用 RESULTS.md 的表画 | 第 9 段 |

---

## 1. 时间分配（建议 20 分钟）

| 段 | 内容 | 时长 | 谁讲 |
|---|---|---:|---|
| 1 | 开场：选题、数据集、分工 | 1.0 min | 组长 |
| 2 | 问题与挑战 | 1.5 min | 组长 |
| 3 | 系统总览：四个模块 + harness | 2.0 min | 组长 |
| 4 | 模块一：Self-Consistency | 2.0 min | SC 组员 |
| 5 | 模块二：Verifier（ThinkPRM） | 2.5 min | verifier 组员 |
| 6 | 模块三：Multi-Agent Debate | 2.0 min | debate 组员 |
| 7 | 模块四：IRCoT | 2.0 min | IRCoT 组员 |
| 8 | **Harness 编排（创新点重点）** | **3.5 min** | harness（你） |
| 9 | 结果汇总与分析 | 2.0 min | 组长 |
| 10 | 局限与结论 | 1.5 min | 组长 |

> 如果只能一个人录，第 4–7 段可以压缩到每段 1.5 分钟，把时间让给第 8 段。

---

## 2. 逐段讲稿要点

### 第 1 段 · 开场（1 min）

画面：仓库 README 或一张分工表。

> 「我们选的是选题二：基于大语言模型的思维链推理。数据集用 AQuA，254 道五选一算术应用题。
> 小组五个人：四个人各做一个推理模块——Self-Consistency、Verifier、多智能体辩论、IRCoT，
> 我做第五块 harness，负责把它们编排成一条能自动决策的流水线，并做统一评测。」

**要点**：先让评委知道「有五个独立贡献」，避免被当成一个大杂烩。

### 第 2 段 · 问题与挑战（1.5 min）

画面：AQuA 的一道样题 + 三个数字。

> 「AQuA 的挑战有三个：
> 第一，题目需要多步算术推理，模型经常在最后一步算错，所以**要多条路径**；
> 第二，多条路径不一定都靠谱，所以**要给路径打分**；
> 第三，模型自己不知道什么时候不确定，所以**要多角色互相质证**。
> 这三种思路分别对应三篇论文，我们各实现了一个模块。
> 但真实系统还有一个问题：**谁来决定一道题该走哪条路、花多少钱、什么时候停？**
> 这就是 harness 要解决的。」

### 第 3 段 · 系统总览（2 min）

画面：一张架构图（可以用 README §3 的 ASCII 图重画）。

讲清三件事：
1. 统一数据契约（`Question` / `Path` / `StageOutcome`）；
2. 插件化：四个模块都是插件，policy 用 JSON 描述流程；
3. 全部可离线回放——**没有 GPU 也能复现所有数字**。

### 第 4 段 · Self-Consistency（2 min）

画面：论文 Figure 1 → 切到终端。

```bash
python -m harness run --policy harness/configs/p1_sc10.json --quiet
```

预期输出要点：`"correct": 218`、`"accuracy": 0.8583`。

> 「同一提示采样 40 条推理路径，对最终答案多数投票。greedy 单路径 77.95%，
> 5 条到 84.65%，10 条 85.83%，40 条 87.40%。
> 注意这里的**边际收益递减**：从 5 条到 40 条，token 涨了 9 倍，只多 7 道题。
> 这个观察直接引出后面的问题——能不能用更少的路算准？」

这张表要念出来：greedy 198 / SC@5 84.65% / SC@10 218 / SC@20 86.61% / SC@40 222。

### 第 5 段 · Verifier（2.5 min）

画面：论文 Figure 1 → `verifier/results/.../README.md` 的表格。

关键讲两个数字：

> 「ThinkPRM 给每条路径打 0 到 1 的过程分。我们跑了三档选择策略：
> n10 上 weighted voting 220、majority 220、best-of-n 218；n40 上三种都是 222。
> 也就是说——**重排几乎没有带来增益**。

为什么？两个原因：

> 「第一，候选覆盖只有 92.13%，多数投票已经拿走 85.83%，可修复的空间只有 16 题，
> 验证器只兑现了 3 题。第二，AQuA 是五选一算术题，而 PRM 是在开放式数学题上训练的，领域错配。」

但它不是没用：

> 「真正有用的是它的**置信度**。`max_path_score ≥ 0.9` 的 242 题准确率 89.3%，
> 低于 0.9 的 12 题只有 33.3%——正好是最难的题。这就成了后面门控的依据。」

⚠️ 主动说清局限：目前实现是**路径级**评分，不是论文里的步骤级投票。**自己说出来比被问出来好。**

### 第 6 段 · Multi-Agent Debate（2 min）

画面：论文 Figure 2 → 终端。

```bash
python -m harness run --policy harness/configs/p4_debate_2048.json --quiet
```

预期：`"correct": 211`、`"accuracy": 0.8307`。

> 「三个角色——直接解、检查单位与假设、独立核对选项——各答一轮，
> 第二轮把同伴的回答截取首尾各 270 字节塞进上下文，再修订一次。
> 1024 预算下 203 → 207，2048 下 206 → 211，第二轮稳定有收益。

但有两个必须说的问题：

> 「第一，**不保证收敛**：19 道题最后没有多数。
> 第二，**也会互相带偏**：我们实测升级到辩论的题里，改对和改错大致是 4:3。
> 这两点正好是 harness 要补的——无多数时谁来裁判？」

### 第 7 段 · IRCoT（2 min）

画面：IRCoT 论文 Figure 1 → `ircot/RESULTS.md`。

> 「IRCoT 的核心是**检索被推理状态驱动**：上一轮推理的最后一句决定下一轮查什么。
> 但 AQuA 没有外部知识语料，所以我们用它的 `nor_qa` 入口做**无检索对照**：
> 212/254，83.46%，比 greedy 高 14 题。这个差距全部来自提示格式，不是检索。

真正的检索实验在知识密集型数据集上：

| 数据集 | EM | F1 |
|---|---:|---:|
| HotpotQA | 0.300 | 0.402 |
| 2WikiMultiHopQA | 0.254 | 0.334 |
| MuSiQue | 0.044 | 0.092 |

> 「MuSiQue 只有 4.4%，说明多跳检索对 8B 模型仍是明显短板。
> 我们不回避这个负结果——它恰好说明**检索增强不是万能的，要看你问的是什么类型的问题**。」

⚠️ 这段的加分点是「诚实分析负结果」，不要含糊过去。

### 第 8 段 · Harness（3.5 min，创新点重点）

这是 6 分「创新点」的主战场，**必须讲透**。分四个层次：

**(1) 它是什么**（30 秒）

> 「Harness 不产生任何答案，它只做四个决定：**这道题走哪条路、花多少钱、什么时候停、失败了退到哪**。」

**(2) 自适应级联**（1 分钟）

```bash
python -m harness demo --policy harness/configs/p3_cascade_real.json --question 29
```

现场输出（提前验证过）：

```
题号 aqua_test_0029    gold=A
阶段        状态      答案   关键指标                         token  调用
sc10       ok        B     counts={B:5,A:1} top1_share=0.83      0    10
verify     ok        B     top1_share=1.00 margin=1.00 max_s  15,202   10
debate     ok        A     counts={A:2,B:1} top1_share=0.67   2,555    6
最终答案 A（来自 debate）   gold=A   ✓ 正确
```

> 「这道题 SC 内部 5:1 倾向 B，验证器也认 B，但两个信号都是**错的**。
> 门控判断它置信度不够，升级到辩论，辩论 2:1 给出 A——正确答案。
> 这就是三级联动的价值：**SC 便宜、验证居中、辩论最贵，只在必要时逐级升级**。」

再补一个「跳过」的例子：

```bash
python -m harness demo --policy harness/configs/p3_cascade_real.json --question 17
```

> 「第 17 题 SC 十票全票一致，门控直接采纳，**跳过验证器**。
> 全量统计下，254 题里只有 49 题触发验证，**跳过 80.7%**。」

**(3) 辩论 + 验证器裁判**（1 分钟）

```bash
python -m harness compare --a harness/runs/p4_debate_2048 --b harness/runs/p8_debate_referee
```

现场输出：

```json
"a_only": 0, "b_only": 6, "p_value": 0.03125
```

> 「辩论有 19 题吵不出多数，我们把三份回答交给 ThinkPRM 当裁判：答对 6、答错 3，
> 而且**从未把原本正确的多数票改错**（a_only = 0）。
> 净 +6 题，McNemar 检验 p = 0.031——**这是全项目唯一统计显著的协同收益**。」

**(4) 异质集成与收益上限**（1 分钟）

```bash
python -m harness.tools.analyze_sources
```

> 「最后一步分析：四个来源的错误到底有多相关？
> SC@10 和 IRCoT 有 29 题分歧，SC@10 和辩论有 33 题分歧——**错误确实不相关**。
> 所以我们做了来源级投票：SC@40 为锚、IRCoT 和辩论各一票，8,293 token/题拿到 **87.80%**，
> 比最强的单模块 SC@40（87.40%）高 1 题、**成本减半**。
>
> 但更重要的是这个数：**四个来源的并集上限只有 89.76%**。
> 也就是说，即便有一个完美的选择器，也只能再拿 6 题。
> **AQuA 上继续堆编排的收益已经饱和，真正的瓶颈在模型本身。**」

这一句是整段录屏最有分量的话——它把「我们做到哪、为什么停在这」说清楚了。

### 第 9 段 · 结果汇总（2 min）

画面：RESULTS.md 的主表 + 帕累托图。

必须出现的一句话：

> 「我们没有做出一个 95% 的系统，但我们把**每个模块的贡献和代价量化清楚了**：
> SC 从 78% 到 87.4%，验证器的重排收益接近零但置信度可用，辩论单独只有 83%，
> 而**编排能把 8k token 的预算用到 87.8%**。」

帕累托图横轴 token/题、纵轴准确率，把下面几点点上去：

| 策略 | 准确率 | token/题 |
|---|---:|---:|
| greedy | 77.95% | 665 |
| SC@10 | 85.83% | 3,834 |
| SC@40 | 87.40% | 16,732 |
| 自适应级联 | 87.01% | 8,245 |
| **异质集成** | **87.80%** | **8,293** |
| 辩论（2048） | 83.07% | 4,459 |

### 第 10 段 · 局限与结论（1.5 min）

必须主动说的三条：

1. **254 题，1 题 = 0.39 个百分点**，除裁判那条（p=0.031）外差距都不显著；
2. **ThinkPRM 是路径级而非步骤级**，与论文原方法有差距；
3. **IRCoT 的 AQuA 结果是无检索对照**，不能当作检索有效的证据。

结论一句话：

> 「多路径、验证、辩论、检索，这四种思路各自都有天花板；
> 我们证明的是——**把它们按成本分级、按置信度路由，可以在不提升模型能力的前提下拿到更好的性价比**，
> 同时用一个统一的评测框架把每个选择的收益和代价都摊开。」

---

## 3. 现场演示清单（照抄即可）

```bash
export PYTHONIOENCODING=utf-8
cd /data/HoT

# ① 契约与策略一览
python -m harness policies

# ② 级联：三级升级，改对了答案
python -m harness demo --policy harness/configs/p3_cascade_real.json --question 29

# ③ 级联：高共识直接放行，跳过验证
python -m harness demo --policy harness/configs/p3_cascade_real.json --question 17

# ④ 裁判：+6 题，p=0.031
python -m harness compare --a harness/runs/p4_debate_2048 --b harness/runs/p8_debate_referee

# ⑤ 分歧结构与上限 89.76%
python -m harness.tools.analyze_sources

# ⑥ 测试：84 项，3 秒
python -m unittest discover -s harness/tests -t .
```

---

## 4. 常见翻车点

| 现象 | 原因 | 处理 |
|---|---|---|
| 中文输出乱码 | 终端编码 | `export PYTHONIOENCODING=utf-8` |
| `找不到候选文件` | 不在仓库根目录 | `cd /data/HoT` |
| `compare` 报 `manifest 不一致` | `harness/runs/<策略>` 是旧配置跑的 | 删掉该目录重跑一次 |
| 输出太长滚屏 | 忘了 `--quiet` 或没清屏 | 演示前 `clear`，长输出用 `\| head -20` |
| 录到服务器密码/IP | 提示符 | 先改 PS1：`export PS1='$ '` |
| 测试里出现 skipped | 正常（缺产物时跳过） | 现场不必解释，除非被问 |

---

## 5. 讲完之后如果被追问

| 问题 | 回答要点 |
|---|---|
| 为什么验证器没用还要做？ | 重排无效但置信度有效，是门控的依据；且这是**可解释的负结果**——领域错配 + 候选覆盖已饱和 |
| 为什么不用 GPT-4？ | 统一用开源 Qwen3-8B，保证四个模块可比；成本可控 |
| 254 题够吗？ | 不够，所以所有差距都报 McNemar 检验，只把 p=0.031 那条当结论 |
| 创新点到底是什么？ | 不是新算法，是**编排 + 量化**：置信度驱动力级联、来源级集成、以及 89.76% 的收益上限分析 |
| 能不能推广到别的数据集？ | 可以，`harness/configs` 换数据源即可；IRCoT 已经在三个多跳数据集上验证过框架可迁移 |

---

## 6. 录完自检

- [ ] 开头 30 秒内说清了选题、数据集、五个人的分工
- [ ] 四个模块每个都出现了：方法一句、结果一个数、局限一句
- [ ] Harness 段讲了：级联、门控跳过率 80.7%、裁判 +6 题 p=0.031、集成 87.80%、上限 89.76%
- [ ] 至少现场跑过一次命令（不是全程念 PPT）
- [ ] 主动说了三条局限
- [ ] 没有出现密码、IP、私人信息
- [ ] 总时长 18–22 分钟
