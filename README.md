# HoT：大语言模型思维链推理实验

本仓库围绕 AQuA 选择题构建四条推理路线，并用统一 Harness 比较准确率、token 成本与模块协同效果：

| 模块 | 作用 | 主要结果 |
|---|---|---|
| [Self-Consistency](self-consistency/README.md) | 多路径采样与答案投票 | SC@10 218/254；SC@40 222/254 |
| [Verifier](verifier/verifier.md) | ThinkPRM 路径评分与置信度选择 | 重排增益有限，置信度适合门控 |
| [Multi-Agent Debate](Multi-Agent-Debate/README.md) | 三角色、两轮辩论 | 2048 上限时第二轮多数票 211/254 |
| [IRCoT](ircot/README.md) | 交错检索推理；AQuA 使用无检索对照 | AQuA 212/254；HotpotQA EM 30.0/F1 40.2；2Wiki EM 25.4/F1 33.4；MuSiQue EM 4.4/F1 9.2 |
| [Harness](harness/README.md) | 统一契约、门控、回退、轨迹与评测 | 自适应级联 221/254；Debate referee 217/254 |

所有主结果使用固定 AQuA test 254 题分母。差异小于 1 题时应结合 McNemar 检验和置信区间解释。

推理模块的代码级调用关系、数据契约、插件协议和典型策略拓扑见
[推理模块结构说明](harness/REASONING_MODULES.md)。

## 快速开始

离线复现主结果不需要 GPU：

```bash
python -m unittest discover -s harness/tests -t .
python -m harness run --policy harness/configs/p3_cascade_real.json
python -m harness run --policy harness/configs/p8_debate_referee.json
python -m harness compare --a harness/runs/p4_debate_2048 --b harness/runs/p8_debate_referee
```

详细结果见 [harness/RESULTS.md](harness/RESULTS.md)，测试分层见 [harness/TESTING.md](harness/TESTING.md)。

终端交互前端可直接输入题目并切换在线或回放路由：

```bash
python -m harness ui
```

进入后可用 `/route 2` 切换路由、`/routes` 查看全部路由、`/help` 查看命令。在线路由支持任意 prompt；回放路由用于输入 AQuA test 题号。终端安装 `rich` 时会显示分栏表格和彩色面板，未安装时自动使用基础文本输出。

如需直接输入新问题并查看 Agent 的模型推理轨迹，使用在线交互模式：

```bash
python -m harness agent
```

也可以单次提问：

```bash
python -m harness agent \
  --ask "13 × 17 等于多少？" \
  --option "A) 211" \
  --option "B) 220" \
  --option "C) 221" \
  --option "D) 222"
```

交互模式会自动读取 `ircot/.env` 中的 `SILICONFLOW_API_KEY`、`SILICONFLOW_BASE_URL` 和 `SILICONFLOW_MODEL`，调用 Qwen3-8B，并展示模型思维链、最终回复与结构化答案。该模式需要联网；开启思考后单题通常需要几十秒。

## 目录

```text
HoT/
├── self-consistency/       # Qwen3-8B 多路径采样、解析、投票与候选导出
├── verifier/               # ThinkPRM 接入、评分、缓存与离线评测
├── Multi-Agent-Debate/     # 三角色两轮辩论与逐题存档
├── ircot/                  # IRCoT 上游代码、AQuA 适配、完整评测与 Harness 预测
└── harness/                # 统一执行器、策略、插件、轨迹和结果汇总
```

## 环境与数据

- 主实验模型：Qwen3-8B；验证模型：ThinkPRM-1.5B。
- Harness 与解析/评测测试只依赖 Python 标准库和仓库内存档。
- IRCoT 的 AQuA 路径使用 SiliconFlow；密钥存放在被忽略的 `ircot/.env`，提交前不得出现真实 key。
- 模型权重、缓存、运行轨迹和临时预测默认忽略；需要作为证据的结果放在各模块 `results/` 或 `exports/` 下。

各模块的运行命令、依赖和限制以模块 README 为准。仓库根目录不保存密钥、模型权重或可再生成的大型中间文件。

## 结果口径

- Greedy：198/254（77.95%）。
- IRCoT `nor_qa` 对照：212/254（83.46%），无外部检索。
- SC@40：222/254（87.40%），16,732 token/题。
- 自适应级联：221/254（87.01%），8,245 token/题。
- Debate + Verifier referee：217/254（85.43%），相对纯辩论多数票净 +6，McNemar `p=0.031`。
- IRCoT 多跳 test（各 500 题）：HotpotQA EM 30.0%、F1 40.2%；2WikiMultiHopQA EM 25.4%、F1 33.4%；MuSiQue EM 4.4%、F1 9.2%。

ThinkPRM 在 AQuA 上几乎没有重排收益，但 `max_path_score` 对难题有区分度。Harness 因此把它用于低成本门控和辩论裁判，而不是无差别重排所有路径。

## 测试

```bash
python -m unittest discover -s harness/tests -t .       # Harness
cd self-consistency && python -m unittest discover -s tests -v
cd ../ircot && python -m unittest discover -s tests -v
cd ../verifier && python -m unittest discover -s tests -v
cd ../Multi-Agent-Debate && python3 summarize.py
```

文档中的数字必须能由对应配置、存档预测或 `summarize.py` 重新计算得到。
