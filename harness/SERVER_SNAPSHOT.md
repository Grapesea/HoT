# 服务器快照（4090 关机前）

> 生成时间：2026-12-08 19:35
> 服务器：`/data/HoT`，分支 `harness-review`，HEAD `128aae7`
> 目的：组长今明关闭服务器，确保所有未入库的东西已在本地留档。

## 1. 已提交进 git（随分支一起走）

关机前把服务器工作区里**所有未提交的改动**都提交了：

```
128aae7  feat(harness): interactive UI, generic agent plugin, live backends and configs
```

本次新增/修改（19 个文件）：

| 类型 | 文件 |
|---|---|
| 新增 | `harness/ui.py`（终端交互前端，401 行） |
| 新增 | `harness/plugins/agent.py`（通用 FINAL 答案 agent） |
| 新增 | `harness/configs/p14_agent_live.json`、`p15_sc_live.json`、`p16_sc_debate_live.json`、`p17_debate_live.json` |
| 新增 | `harness/tests/test_agent.py`、`harness/tests/test_ui.py` |
| 修改 | `backends/__init__.py`（在线后端增强）、`cli.py`（新增 `agent` / `ui` 子命令）、`plugins/self_consistency.py`（支持少于 5 个选项、中文答案解析）、`plugins/__init__.py`、若干文档 |

验证：服务器与本机均 **84 项测试全过**。

> ⚠️ 之前只检查了 `git status` 里的 `??`，漏掉了 10 个 `M`（已修改未提交）文件——
> 这次一并提交，否则 `self_consistency.py` 的在线改进会丢。

## 2. 未入库但已备份到本地

打包下载到 `_backup/server/`（482 个文件，51.7 MB，已被 `.gitignore` 忽略）：

| 目录 | 大小 | 内容 |
|---|---:|---|
| `harness/runs/` | 3.8 MB | 7 个演示 run + `_demo_full` / `_demo_smoke` / `_tests` |
| `ircot/predictions/` | 29 MB | IRCoT 原始预测输出（220 个文件） |
| `ircot/official_evaluation/` | 11 MB | 官方评测脚本输出 |
| `ircot/instantiated_configs/` | 304 KB | 运行时的实例化配置 |
| `verifier/verifier/cache/` | 9.2 MB | ThinkPRM 评分缓存（有它可跳过 GPU 重算） |
| `ircot/.env` | 287 B | **含 SiliconFlow API key，注意保密** |

## 3. 有意**没有**下载的大件

| 路径 | 大小 | 为什么可以不存 | 怎么重建 |
|---|---:|---|---|
| `ircot/processed_data/` | 1.8 GB | 由 `raw_data` + `processing_scripts/` 生成；AQuA 部分极小，多跳部分已无重跑需求 | `python ircot/processing_scripts/process_aqua.py` 等 |
| `ircot/raw_data/` | 2.2 GB | 公开数据集，可重新下载 | `bash ircot/download/raw_data.sh` |
| `verifier/verifier/models/` | 3.4 GB | ThinkPRM-1.5B 权重，公开 | `python -m verifier.download_model` |
| `/data/venv_thinkprm/` | 5.7 GB | 临时虚拟环境（vLLM 0.10.2 + torch 2.8） | `python -m venv /data/venv_thinkprm && pip install vllm==0.10.2` |

**关键判断**：三份多跳实验结果（HotpotQA / 2Wiki / MuSiQue）的 predictions、chains、官方指标都已在 `ircot/results/` 里提交，**重跑不需要 raw_data**；只有想换配置再跑才需要。

## 4. 关机后本地怎么继续

```bash
cd D:\HoT

# 代码：从 bundle 恢复（含 main + harness-review@128aae7）
git clone D:\HoT\_remote\harness_review.bundle HoT-push
cd HoT-push && git checkout harness-review

# 备份的产物：按需拷回
#   _backup/server/harness/runs/          → harness/runs/
#   _backup/server/verifier/verifier/cache/ → verifier/verifier/cache/
#   _backup/server/ircot/                 → ircot/（.env 单独保管）
```

## 5. 待办提醒

1. **`ircot/.env` 里有 API key**，已存到 `_backup/server/ircot/.env`；如果这个 key 用过多次，建议换新并更新该文件；
2. **服务器密码**在群里出现过，关机后建议一并轮换；
3. `harness-review` 分支仍未 push 到 GitHub（服务器连不上），需要从能上网的机器用 bundle push；
4. 录屏素材（`harness/runs`）已在本机备份，即使服务器关了也能演示——只是 `p14–p17` 的 live 路由需要模型服务，离线跑不了。
