# AQuA Self-Consistency

在 AQuA 上比较 Qwen3-8B 的贪心 CoT 与多路径投票。每题生成 1 条贪心回答和 40 条随机采样回答，分别使用前 1、5、10、20、40 条采样计票。

> 状态：已完成。AQuA test 254 题上，SC@10 为 218/254（85.83%），SC@40 为 222/254（87.40%）；4 项解析器测试通过。导出候选供 Verifier 与 Harness 回放。

## 在 pro6000 上运行

从项目根目录运行以下命令。已验证的环境使用 Python 3.12，推理依赖版本见 [requirements.txt](requirements.txt)。

```bash
cd self-consistency
source .venv-inference/bin/activate
```

以下命令读取已有回答并重新评分。

```bash
python -m self_consistency.score runs/paper_aqua_test254_seed42
```

以下命令运行完整测试。如果输出目录已有部分路径，生成器会从中续跑。

```bash
bash scripts/run_full.sh runs/test254_rerun
```

启动脚本使用物理 GPU 4、5，各处理 127 道题。全量配置使用种子 42、四组提示示例、温度 0.7、top-k 40，每条路径最多生成 32,768 个 token。模型权重从服务器现有的 Qwen3-8B 缓存加载。

解析器测试使用 Python 标准库的 unittest。

```bash
python -m unittest discover -s tests -v
```

验收命令：

```bash
python -m self_consistency.export_candidates --run runs/paper_aqua_test254_seed42 --n 10 --out exports/
python -m self_consistency.export_candidates --run runs/paper_aqua_test254_seed42 --n 40 --out exports/
```

## 项目文件

- `self_consistency/` 包含生成、选项解析和投票评分代码。
- `scripts/run_full.sh` 启动全量生成并在完成后评分。
- `tests/` 包含解析器回归测试。
- `data/` 保存官方开发集、测试集和论文中的四组示例。
- [全量实验目录](runs/paper_aqua_test254_seed42/) 保存实际提示、原始回答、逐题票数、准确率曲线和此次运行的代码快照。运行命令与校验值见该目录的 `protocol_manifest.json`。
- [候选导出说明](exports/README.md) 记录 N=10/N=40 的候选格式、数量、字节数和验收结果。
- `logs/` 保存环境安装日志。

## 结果口径

| 配置 | 正确题数 | 准确率 | 生成 token/题 |
|---|---:|---:|---:|
| greedy | 198 | 77.95% | 665 |
| SC@10 | 218 | 85.83% | 3,834 |
| SC@40 | 222 | 87.40% | 16,732 |

SC 的投票在最高票并列时弃权。Verifier 离线评估若改为按首次出现打破并列，N=10 会得到 220，这是评估口径差异，不应与 SC@10 的 218 混用。
