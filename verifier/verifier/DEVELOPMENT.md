# Verifier 开发记录

已完成无需权重即可验证的通用流程和 ThinkPRM 接入入口。没有下载权重、安装推理依赖或运行真实模型。所有新增文件均在工作区内。

## 文件与功能

| 文件 | 内容 |
|---|---|
| `core.py` | 题目序列化、调用独立步骤切分模块、五种通用聚合、答案选择、官方实例适配、缓存 |
| `splitter.py` | 独立步骤切分模块：`<think>` 清洗/提取、LaTeX/缩写掩码保护、`structured`/`paragraph`/`sentence`/`hybrid` 四种策略及前缀规范化 |
| `config.py` | 按模块位置定位默认模型与缓存目录，集中默认值及显式路径解析 |
| `runtime.py` | 按配置延迟加载本地 ThinkPRM、参数映射、释放实例引用 |
| `third_party/ThinkPRM/` | 固定版本的官方源码；仅接入 ThinkPRM，开放显存比例参数 |
| `download_model.py` | 独立下载模型仓库，默认下载至验证流程使用的本地权重目录 |
| `__main__.py` | 候选 JSONL 批量验证、离线策略比较 |
| `examples/` | 配置、候选路径和独立标签示例 |
| `../tests/test_verifier.py`、`../tests/test_splitter.py` | 无权重的通用逻辑、独立步骤切分与接口测试 |

## Harness 调用

通用部分只依赖 Python 3.9 及以上的标准库。官方源码已放在 third_party/ThinkPRM；真正加载时仍需另备推理环境和本地权重，Python 和 CUDA 版本以所用推理依赖要求为准。

```python
import json
from verifier import Verifier

config = json.load(open('verifier/examples/thinkprm.json'))
with Verifier(config) as verifier:
    result = verifier.verify(question, paths)
```

`question` 和 `paths` 沿用设计文档。模型在第一次缓存未命中且有非空推理的 verify 调用时加载，也可显式调用 `load()`。结束时调用 `unload()`，或使用上面的上下文管理器。没有权重时，需要模型评分的验证会报出本地目录缺失；缓存命中、全为空推理和离线评估不加载模型。

所有配置均有默认值，也可以直接使用 `with Verifier() as verifier:`。实际推理前仍需将权重放入默认模型目录，或显式覆盖 runtime.model_path。解析后的有效配置可通过 verifier.config 查看。

运行入口只接受已有本地模型目录。runtime.model_path 省略时，通过 config.py 的 __file__ 定位本 verifier 模块内的 models/ThinkPRM-1.5B，转换成绝对路径，不依赖运行目录，也没有写死开发者电脑的路径。可显式覆盖为其他本地目录。验证流程不修改 HF_HUB_OFFLINE 或 TRANSFORMERS_OFFLINE，保留宿主进程原有设置；vLLM 接收检查后的本地绝对路径，官方 tokenizer 显式使用 local_files_only=True，不提供自动下载逻辑。verifier.model 默认 launch/ThinkPRM-1.5B，这是 Hugging Face 的“发布者/模型名”标识，用于记录模型身份，不是本地路径，也不会用于自动下载。自动加载仍只创建 ThinkPRMAdapter，尚未按模型名称分派其他适配器；更改模型名称不会自动推导新的权重路径。

也可继续注入已有官方实例：

```python
from verifier import ThinkPRMAdapter, Verifier
verifier = Verifier(config, adapter=ThinkPRMAdapter(official_model))
```

注入时参数以已有实例为准，config 应如实记录实际设置。注入实例的生命周期由调用方管理，unload 不释放外部持有的模型。自动加载模式会删除本模块的实例引用并尝试清理未使用显存，但不承诺销毁 vLLM 所有进程资源；彻底释放资源应结束独立推理进程。

## 下载模型权重

下载脚本独立于验证流程，需显式运行。从项目根目录执行：

```sh
python3 -m pip install huggingface_hub
python3 -m verifier.download_model
```

默认从 launch/ThinkPRM-1.5B 下载整个模型仓库至本 verifier 模块内的 models/ThinkPRM-1.5B，与验证流程共用 config.py 中定位得到的绝对路径。即使从其他目录执行脚本，默认下载目标也不会改变。脚本不加载模型，不需要安装 torch 或 vLLM；只有实际下载时才导入 huggingface_hub。

可以显式指定目标目录：

```sh
python3 -m verifier.download_model --output-dir /path/to/ThinkPRM-1.5B
```

也支持 `python3 verifier/download_model.py` 直接执行；从其他目录运行时，可传入脚本的绝对路径。显式指定的相对目标路径相对当前工作目录，绝对路径直接使用，支持 `~` 展开。指定其他目录后，验证配置中的 runtime.model_path 也需指向该目录，下载脚本不会修改配置文件。

`--model` 可覆盖模型仓库，`--revision` 可固定分支、标签或提交哈希；省略时使用默认仓库的当前版本。下载使用官方 snapshot_download(local_dir=...)，目录由下载库创建；重复执行可复用目标目录内的下载元数据。脚本不会删除旧目录或清理已有文件，不同模型或不兼容版本建议使用各自目录。网络或下载错误会抛出，不会打印下载成功。本轮未安装下载依赖或实际下载权重，仅用模拟下载接口验证参数与路径。

下载接口依据：[Hugging Face 下载说明](https://huggingface.co/docs/huggingface_hub/en/guides/download)。

## 运行文件接口

以下命令从项目根目录执行，输入、输出和配置文件参数中的相对路径相对当前工作目录。省略模型与缓存路径时，默认位置固定在本 verifier 模块内：

```sh
python3 -m verifier --help
python3 -m verifier verify --config verifier/examples/thinkprm.json --input verifier/examples/candidates.jsonl --output verifier/predictions.jsonl
python3 -m verifier evaluate --predictions verifier/predictions.jsonl --labels verifier/examples/labels.jsonl --output verifier/report.json
```

第二条命令须待本地权重和推理环境准备好后执行，本次未执行。运行时通过 `verifier.third_party.ThinkPRM.prm` 加载模块内的官方源码，无需设置 PYTHONPATH，不依赖系统中另一份 prm 或 utils 包；验证过程不自动克隆源码、安装依赖或下载权重。配置优先使用 JSON；YAML 需要额外的 PyYAML。

候选文件每行是 `{"question": {...}, "paths": [...]}`，question 必须带唯一 id。输出每行是 `{"id": ..., "result": {...}}`。标签文件独立保存为 `{"id": ..., "answer": "A"}`，不传入 Verifier。批量入口只转发规定的题目和路径字段，剔除额外标签、参考解析等字段。直接 Python 调用时，上游仍应遵守不传入标准答案的约定。

输出文件必须不存在，防止覆盖先前实验。中途失败时保留已写出的结果和缓存；改用新输出文件重跑即可复用完成的评分。不实现并发写缓存或自动重试。

## ThinkPRM 评分与参数

默认 Structured 结构感知切分（`verifier/splitter.py`），直接使用适配器提供的路径评分。官方字段 prefix_score 在 ThinkPRMAdapter 内部转换为统一的 path_score，不作为公共配置值。本地集成将 `ThinkPRM.predict_correctness_batch` 对齐为与官方论文评测端（`APIThinkPRMVerifier`）一致的**两阶段受控生成**：第一阶段生成验证思维链至 `</think>` 或 `Is the solution correct?`（或达到生成上限），第二阶段统一补齐 `</think>\nIs the solution correct?` 并通过 `MultipleChoiceLogitsProcessor` 在 `' Yes'` 与 `' No'` 上执行 1-token 约束二选一解码并计算温度缩放概率；本项目负责将题目和选项序列化，组织步骤，映射输出。该两阶段机制消除了原单阶段实现中思考未完截断时误取中间英文 `' Yes'/' No'` 产生伪高分的问题，并修复了相反标签未进入 top-k logprobs 时触发空列表 `IndexError` 的崩溃隐患。

当前 ThinkPRM 配置省略 scoring.aggregation，返回的 aggregation_method 为 null，表示没有执行步骤分数聚合。显式传入非空聚合方法会在模型加载前提示“ThinkPRM 只支持路径级评分，不支持步骤分数聚合。”。

模型能力由适配器在代码内声明：requires_steps 表示输入是否需要切分，default_splitter 表示默认切分方式，score_level 为 path 或 step。ThinkPRM 分别为 True、structured、path；是否需要切分与输出评分粒度相互独立。不需要切分的适配器会忽略外部 splitter，收到原始 reasoning 和 steps=None。未声明属性的注入适配器按需要 Structured 切分、提供路径评分处理。`scoring.think_mode` 默认 `auto`（自动剔除空/草稿 `<think>` 或 `< thi nk >` 标签，并在正段仅为裸答案存根或为空时保留 `<think>` 内部推导；也可显式指定 `prefer_answer`、`prefer_think`、`strip_tags`）。

步骤评分的扩展接口保留：注入适配器需声明 score_level='step' 并返回 step_scores。Weighted Voting 默认采用 Product，Best-of-N 默认采用 Min，也可以通过 scoring.aggregation 显式覆盖。比较选择策略的正式实验应固定同一种聚合方法，避免同时改变两个因素。当前只实现 ThinkPRM 真实模型适配，步骤评分和无需切分的接口用模拟适配器验证。

主实验固定 `n_verify=1`、`temperature=0.0`，当前默认值与示例配置均保持这一设置。评分失败不自动重试，失败率属于实验结果的一部分。

- `max_new_tokens` 映射到官方生成上限，同时修正官方实例的 `sampling_params.max_tokens`。
- `max_model_len` 控制包含输入在内的上下文预算，需要大于生成上限并为输入留足空间。
- `temperature`、`n_verify`、`seed`、`decision_temperature` 传给官方构造函数。多次验证的分数平均由官方执行；多次采样要求 temperature 大于零。当前未扩展官方接口以返回每次验证的分数，n_verify>1 时仍存在失败值 -1 混入官方均值、无法从最终均值识别的问题；本轮只完善单次验证的失败处理。
- `tensor_parallel_size` 和 `enable_prefix_caching` 支持配置。
- `runtime.gpu_memory_gb` 指定每张参与 GPU 的显存预算，单位为 GiB（1 GiB = 1024³ 字节）。省略或为 null 时，按 verifier.model 的末段名称选择：ThinkPRM-1.5B 为 6 GiB、ThinkPRM-7B 为 20 GiB、ThinkPRM-14B 为 40 GiB。未知型号需显式填写预算；更改模型名称后仍需将 runtime.model_path 指向对应权重。
- ThinkPRMAdapter.load 委托 runtime.py 读取可见 CUDA GPU 的总显存，按 `gpu_memory_gb * 1024**3 / total_memory` 换算成比例，传给官方 gpu_memory_utilization。例如 1.5B 在总显存 24 GiB 的 GPU 上使用 6 GiB 预算，对应比例 0.25。它不是占当前剩余显存的比例。
- 这些默认值是 BF16/FP16 推理的初始预算估计，不是实测最低需求或严格的进程显存上限。1.5B 先采用 6 GiB，是否够用还取决于上下文、批量大小、KV 缓存和 CUDA 开销；真实推理时需测量后调整。预算不足或超过单卡总容量时应调整配置，不会自动扩大预算、截断输入或重试。
- tensor_parallel_size 大于 1 时，预算仍按每卡计算，不自动除以卡数；目前要求参与的可见 CUDA GPU 容量相同，以便用同一比例表达同一预算。CUDA_VISIBLE_DEVICES 决定参与设备的本地编号。无足够可见 GPU、非法预算或异构容量会在创建模型前报错。
- 目前只接入官方 vLLM 实现。不实现 Transformers 后端或其它模型。dtype 仍使用官方默认值。显存参数通过本地源码开放的构造参数直接传递，不临时替换 LLM，也不修改全局导入路径。

`step_labels` 与验证文本保留，文本列表对应多次验证结果。`outcome_score`、`step_scores` 留空，不把步骤标签当作连续概率。五种聚合函数保留为通用组件，ThinkPRM 当前只提供路径连续评分，不能直接开展步骤概率聚合消融。

## 当前配置默认值

默认值集中保存在 config.py。外部按需覆盖模型名称、模型路径、切分方式、选择方法、步骤聚合方法或缓存路径；运行引擎及生成参数保留为高级覆盖项。无需配置模型评分类型或官方评分字段名。

| 配置 | 省略时的实际行为 |
|---|---|
| verifier.model | 记录为 launch/ThinkPRM-1.5B |
| 适配器 | 未注入时创建 ThinkPRMAdapter；backend 尚未用于模型分派 |
| runtime.model_path | 本 verifier 模块内 models/ThinkPRM-1.5B 的绝对路径 |
| runtime.engine | vllm |
| runtime.max_model_len | 8192 |
| runtime.tensor_parallel_size | 1 |
| runtime.enable_prefix_caching | true |
| runtime.gpu_memory_gb | null，按 ThinkPRM 大小选用每卡预算；当前 1.5B 为 6 GiB |
| generation.max_new_tokens | 2048 |
| generation.n_verify / temperature / seed | 1 / 0.0 / 0 |
| generation.decision_temperature | 1.0 |
| scoring.splitter | 模型适配器的默认值，ThinkPRM 为 structured；支持 structured / paragraph / sentence / hybrid，不需要切分时完全忽略 |
| scoring.think_mode | 默认为 auto；支持 auto / prefer_answer / prefer_think / strip_tags，默认时不写入有效配置与缓存额外字段 |
| scoring.aggregation | 路径评分模型不聚合；步骤评分模型按选择方法默认为 product 或 min |
| selection.method | weighted_voting |
| cache_path | 本 verifier 模块内 cache/scores.jsonl 的绝对路径；显式填写 null 可关闭磁盘缓存，内存复用仍保留 |

示例文件省略模型路径和缓存路径，使用模块内的默认目录，也可使用空配置 {}。路径规则如下：省略路径时根据模块代码位置定位；显式填写相对路径时根据创建 Verifier 时的当前工作目录解析；显式填写绝对路径时直接使用。显式路径支持 ~ 展开，解析后的有效配置保存为绝对路径。显式填写 verifier/models/... 仍属于自定义相对路径，不会自动获得默认路径的定位规则，因此想使用模块内默认目录时应省略相应字段。

模型目录不存在时报错，不会下载；缓存目录在首次写入时自动创建。省略路径与显式填写同一实际路径使用相同缓存标识，version 固定为 1。默认路径随整个 verifier 文件夹迁移，无需硬编码本机项目目录；模型与缓存均保存在该模块文件夹内。

## 缓存与结果

JSONL 保存适配器返回的统一评分结果、输入、参与缓存身份的有效配置和评分耗时。缓存身份包含题目、候选路径、模型名、评分粒度、有效切分方式以及运行和生成配置，但排除部署资源参数 runtime.gpu_memory_gb；调整预算不会让已有原始评分缓存失效，也不会修改 verifier.config 中的实际配置。更换模型权重或修改影响评分的实现时，应使用新缓存文件或清理对应缓存，不能仅替换相同目录下的权重。选择策略和聚合方式不影响原始评分缓存。

内部 version 按本轮约定保留为固定值 1，不随运行次数自动变化，也不用于保存代码历史。缓存用于复用同一输入与配置下的模型评分，例如切换答案选择策略时无需重跑模型。目前没有真实模型实验缓存，不涉及历史评分迁移。

`elapsed_seconds` 是本次 verify 耗时，`scoring_seconds` 是原始评分阶段耗时，首次调用可能包含加载时间。缓存命中保留原始评分耗时，不代表本次重新消耗了这些时间。vLLM 真实推理直接从底层 `prompt_token_ids` 与两阶段 `token_ids` 提取精确的逐路径 `prompt_tokens`、`completion_tokens`、`total_tokens`，并在单题返回结果与离线 `evaluate` 报告中汇总 `token_usage`（含截断路径计数与截断率）；未提供底层 token ID 的模拟适配器保持 `token_usage=None`，不以字符数估算冒充 token 用量。同时逐路径记录第一阶段思维链的 `finish_reason`（`'stop'` 表示遇到 `</think>` / 停止词或 EOS 自然停止，`'length'` 表示达到生成 token 上限被截断后转入强制二选一判定）与布尔标记 `truncated`。

confidence 按选择模式计算：

- Weighted Voting：top1_share 为最高答案票权占总票权的比例；margin 为第一、第二名答案累积票权之差除以总票权。唯一答案且总票权大于零时 margin 为 1，总票权为零时为 0。
- Best-of-N：先对每个有效答案取其最高有效路径分 best_score。top1_share 为获胜答案的 best_score；margin 为它与其他答案中最高 best_score 的差。只有一个有效答案时，margin 为该答案的 best_score；无有效答案或最高分不大于零时，margin 为 0。同一答案的其他路径不作为第二名。
- max_path_score 在两种模式下均为参与选择的有效路径中的最高分，无有效路径时为 0。answer_scores 仍返回答案累积票权，Best-of-N 的 margin 不使用该字段。

这些指标不是校准后的正确概率，Harness 路由时需要按模式确定阈值。例如 100 条 A 路径各得 0.8、一条 B 路径得 0.9，Best-of-N 选择 B，top1_share 为 0.9，margin 为 0.1。

answer=None 的路径保留但不参与选择。同分按输入先后决定。有效评分全为零时仍按规则选出答案，总状态为 no_positive_score，区别于评分失败。

ThinkPRM 返回 -1、缺失分数、非数值、非有限数或超出 [0, 1] 的分数时，该路径保留 verification_cot、step_labels、steps、token 统计以及 finish_reason / truncated 状态，记录 status=invalid_score、path_score=None 及 failure_reason，不参与选择。具体是思维链截断还是其它生成/对数概率异常可直接结合 `truncated`、`finish_reason` 与验证文本排查。空推理也记录 failure_reason。失败结果会写入缓存，缓存命中不会重新评分或重试；排查修复后需要重新验证时，应使用新的缓存文件。

部分路径失败时，只从剩余有效且有答案的路径中选择；没有可选路径时（包括所有评分失败、全部空推理、全部 answer=None 或输入为空），返回 answer=None、status=no_valid_path，三个 confidence 指标均为 0。Verifier 不执行多数投票回退，由 Harness 读取该状态，采用已获得的 Self-Consistency 答案并记录回退。当前仓库没有 Harness 实现；离线 evaluate 也不会隐式回退，None 按错误答案计入准确率。

模型加载、批量生成异常及批量结果数量不匹配仍直接抛给 Harness，不将这些异常伪装成单条评分失败。reasoning 不要求另外拼接 answer，也不检查二者一致性，答案提取仍由上游负责。

空字符串或全空白推理切分后 steps=[]，保留其原始位置及答案，标记 status=empty_reasoning、path_score=None，不送入模型、不参与 Verifier 选择。混合输入只对非空推理评分，再按原顺序合并结果并缓存；全为空推理时也无需加载模型。离线多数投票仍按候选答案计票，候选覆盖率也保留这些答案，以反映上游候选池。

规则切分不保证语义准确。Product 在对数空间累加后恢复浮点分数，极长路径仍可能下溢；ThinkPRM 直接使用路径评分，不执行 Product。

## 实验与验证

离线 evaluate 在同一批已评分路径上比较 Majority Voting、Weighted Voting 与 Best-of-N，输出准确率、候选覆盖率和逐题结果。多数投票仅作为离线对照，不代替 Self-Consistency 的生产接口。标签与预测的题目集合必须相同，以免漏题造成准确率偏高。答案按照上游规范化结果精确匹配，适合 AQuA 的选项字母。

验证命令：`python3 -m unittest discover -s tests -v`。本轮 43 项测试全部通过，覆盖独立步骤切分模块（CoJ/Markdown 显式步骤头与列表、Qwen3 `<think>` / `< thi nk >` / `< think >` 空块剔除与内部推导自适应提取、LaTeX 多行公式与货币/缩写/序号掩码保护、冒号导引句前向合并、切分后为空跳过推理及 `think_mode` 缓存隔离）、选择策略差异、缓存复用及配置隔离、批量输出和离线评估、生成预算映射与无本地模型时拒绝加载，以及 Best-of-N 的不同答案比较、同答案多路径、并列、单答案、零分和无有效答案，空推理跳过模型、混合路径顺序和缓存复用，非法评分及验证文本保存、失败缓存复用、单次全失败不重试、有效零分与失败的区别、固定 version=1、单次贪心验证默认值，ThinkPRM 两阶段强制二选一评分（排除思考中途 Yes/No 干扰、缺失相反标签 logprob 安全回退不抛 IndexError、多次调用保持 max_tokens 不变）、精确 token 消耗统计与自然停止/截断判定透传，以及 ThinkPRM 路径评分与通用步骤聚合接口。还覆盖默认路径、默认磁盘缓存创建及等价默认值复用、路径覆盖、关闭磁盘缓存、步骤默认聚合及覆盖、不需要切分时忽略 splitter。下载测试覆盖默认路径与验证路径一致、自定义目录/模型/版本、命令行参数、缺少可选依赖时的提示和下载失败传播。还覆盖切换工作目录后默认模型与缓存路径不变、显式相对路径随运行目录解析、绝对路径保持一致，以及下载函数和命令行共享固定默认目标。测试缓存均使用临时目录，没有向默认缓存写入模拟评分。测试用模拟对象代替模型和网络下载，没有验证真实依赖兼容性、下载或准确率。

## 本轮修改：模块内官方源码与显存预算

官方仓库：https://github.com/mukhal/ThinkPRM 。本次克隆至 `verifier/third_party/ThinkPRM`，基准提交固定为 `045b1aed5d72301690a8fc08e846c90b757672c8`，保留原仓库 LICENSE 和 Git 记录。本次没有安装推理依赖或下载模型权重。

官方源码只修改两个文件：

- `prm/thinkprm.py`：在构造函数末尾新增 gpu_memory_utilization，默认 0.8，替代内部硬编码的 0.98；同时把两个 utils 导入改成相对导入，避免与 Harness 顶层包冲突。
- `prm/__init__.py`：只导出 ThinkPRM，避免加载其它 PRM 及其不相关依赖。其他模型源码仍保留上游原状，不由当前适配器加载。

模块侧新增按模型大小选择的 GiB 预算、加载时的比例换算和预算校验，示例配置显式填写 6 GiB；原始评分缓存排除该资源参数。Verifier.verify 等公共调用方式、已有实例注入、答案选择逻辑和仅本地权重加载规则保持不变。

新增 5 项标准库测试，使用模拟 CUDA 容量验证三种型号的预算和显式覆盖、非法预算与设备配置、可见设备编号，以及预算变更后的磁盘缓存命中。在模拟推理依赖下实际导入并构造这份官方 ThinkPRM，检查默认 0.8、显式传参和 runtime 到 LLM 的完整透传，同时验证已有顶层 prm/utils 包不会干扰接入。未运行真实 GPU 推理，6 GiB 预算仍待实测。

随后处理 HF 环境变量：runtime.py 中两处离线变量赋值保留为注释，说明禁用原因是避免改变 Harness 共享的 HF 状态，仅在独立离线进程中考虑恢复。官方 tokenizer 加载新增 local_files_only=True，并在旁边注释说明仅加载本地文件、无需修改全局离线设置。现有集成测试补充检查该参数，以及加载成功、构造异常时环境变量均保持原样；原本不存在的键仍不存在，原本已有的值不被覆盖。

随后修复官方 vLLM 版 `prm/thinkprm.py` 的两处原生问题并补齐统计元数据：

- **两阶段受控判定与防崩溃修复**：原仓库跑论文实验使用的是 SGLang 版 `APIThinkPRMVerifier`，而单进程 vLLM 版 `ThinkPRM.predict_correctness_batch` 采用单次自由生成并在全文扫描 `' Yes'/' No'`，在验证思维链超长截断时会误取思考中途的 `' Yes'/' No'` 产生伪分数，且当相反 token 未进入 top-k logprobs 时会因 `scores=[]` 在 `prefix_scores[-1]` 触发 `IndexError`。现将 `predict_correctness_batch` 改为两阶段生成（第一阶段遇到 `'</think>'` 或 `'Is the solution correct?'` 停止，第二阶段补齐 `'</think>\nIs the solution correct?'` 并通过 `MultipleChoiceLogitsProcessor` 约束生成 1 个 `' Yes'/' No'` token），同时使用对数空间稳定化计算概率并在对数概率缺失时安全返回 `-1.0`（映射为 `invalid_score`），且不原地覆写 `self.sampling_params`。
- **精确 Token 统计与自然停止/截断识别**：在 `ThinkPRM`、`VerificationResult`、`Verifier.verify()` 与离线 `evaluate()` 中打通 `prompt_tokens`、`completion_tokens`、`total_tokens`、`finish_reason`（`'stop'` 自然停止 vs `'length'` 截断）与 `truncated` 字段，支持直接持久化缓存与实验报告汇总。

下一步需要已有本地权重和 GPU 推理环境，完成一次真实调用并检查评分有效率、截断率、上下文预算和验证文本，再接入小组候选集开展实验。真实数据实验和部署性能均未完成；这些限制没有用模拟数据结果替代。

官方接口依据：[ThinkPRM 实现](https://github.com/mukhal/ThinkPRM/blob/main/prm/thinkprm.py)。
