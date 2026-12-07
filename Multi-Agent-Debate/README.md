# Multi-Agent Debate · AQuA

三个角色共用一个 Qwen3-8B 实例。第一轮各自直接求解、检查单位与假设或独立核对选项。第二轮每个角色读取自己的首轮回答和两位同伴的首轮回答，然后修订。对每份长回答取开头和结尾各 270 个 UTF-8 字节；记录里保存完整原文。每轮至少两个角色给出相同有效选项才形成多数。评分以全部 254 道测试题为分母。

> 状态：已完成。两种生成长度各保存 254 道题的逐题记录；`summarize.py` 可从原文重新计票并核对汇总、token 和脚本哈希。Harness 通过 `p4_debate_1024/2048` 回放同一批结果。

| 每次回答的 token 上限 | 首轮多数票 | 第二轮多数票 | 改对 | 丢分 |
|---|---:|---:|---:|---:|
| 1024 | 203/254 | 207/254 | 10 | 6 |
| 2048 | 206/254 | 211/254 | 9 | 4 |

首轮成绩来自第二轮实际使用的同一批首轮回答。两轮差异包含同伴意见和额外一次复核的共同作用。每题共调用同一模型六次，temperature 为 0，关闭 thinking 模式。

## 核对已发布结果

在本目录运行以下命令。仅使用 Python 标准库，无需访问模型。脚本从 508 份逐题记录的原文重新提取选项并计票，同时核对汇总、token 用量与实验脚本哈希。

```bash
python3 summarize.py
```

当前输出：

```text
1024: 203 -> 207 / 254; gained=10, lost=6, no_final_majority=23
2048: 206 -> 211 / 254; gained=9, lost=4, no_final_majority=19
```

原始记录位于 `runs/test_both/{1024,2048}/item_*.json`。文件编号从 0 开始，对应测试集行号。每份文件包含题目、标注、两轮各三条回答及投票。每档结果和整次实验的配置分别见该档的 `summary.json` 和上一级的 `config.json`。

## 重新运行

正式脚本使用 Linux、Python 3 标准库和兼容现有服务的聊天接口。运行主机上的 `http://127.0.0.1:18080/v1/chat/completions` 应能访问 Qwen3-8B，接受 `enable_thinking` 参数并返回 token 用量。脚本按 1024、2048 的顺序执行，逐次生成后保存，可断点续跑。

从本目录执行以下示例，将新的运行与存档隔离。将环境变量 `AQUA_TEST` 设为已有测试集的绝对路径。

```bash
work=$(mktemp -d)
mkdir -p "$work/Multi-Agent-Debate" "$work/shared/datasets/AQuA"
cp run_test_both.py "$work/Multi-Agent-Debate/"
cp "${AQUA_TEST:?请先设置 AQuA test.json 的路径}" "$work/shared/datasets/AQuA/test.json"
python3 "$work/Multi-Agent-Debate/run_test_both.py"
```

题干、选项与标准答案来自 Ling 等人的 [AQuA 数据集](https://github.com/google-deepmind/AQuA)。使用未分词的 `test.json`，SHA-256 记录于实验配置，启动时会校验。模型输入只包含题目与选项，标准答案用于本地评分。

## 与其他模块的接口

Harness 的 Debate 插件直接读取 `runs/test_both/{1024,2048}/item_*.json`，统一成 `Path` 与 `StageOutcome`。第二轮多数票结果为 207/254 与 211/254；`p8_debate_referee` 只对 19 道无多数题调用 ThinkPRM 裁判，最终提升到 217/254。
