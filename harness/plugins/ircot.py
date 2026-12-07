"""IRCoT 模块适配：读取该模块 ``runner.py`` 产出的 prediction JSON。

模块侧的输出格式（``commaqa/inference/configurable_inference.py``）是一个字典：

```json
{"aqua-test-000000": "……推理……The answer is (D).", "aqua-test-000001": "……"}
```

本题库里 AQuA 用的是 ``nor_qa`` 入口（AQuA 没有外部检索语料，模块 README 也这么写），
提示词与 ``self-consistency`` 使用同一套 Table 14 四示例，因此它的结果可以和 SC 直接对比。

两种用法：

- ``kind="predictions"``：读已有 prediction 文件（也可以给目录或通配符，取最新一份）；
- 生成侧：先在 ``ircot/`` 下执行
  ``python runner.py nor_qa qwen3-8b aqua write --prompt_set 1`` 与
  ``python runner.py nor_qa qwen3-8b aqua predict --prompt_set 1``，
  再把产物路径填进 policy（需要 SiliconFlow 的 API key，见 ``ircot/.env``）。
"""
from __future__ import annotations

import json
import re
import sys
from typing import Any

from .. import layout
from ..contracts import Path, Question, StageOutcome

IRCOT_DIR = "ircot"
PROMPT_ID = "ircot_nor_qa_4shot"
_FALLBACK = re.compile(
    r"(?:final\s+)?(?:answer|option|choice)\s*(?:is|:)\s*\(?([A-E])\b", re.IGNORECASE)


def normalise_choice(text: str) -> str | None:
    """优先复用 ircot 模块自己的 ``normalize_choice``，保证口径一致。"""
    try:
        root = str(layout.resolve(IRCOT_DIR))
        if root not in sys.path:
            sys.path.insert(0, root)
        from metrics.aqua_choice import normalize_choice  # type: ignore

        answer = normalize_choice(text)
        return answer or None
    except Exception:  # 模块缺失时退回本地正则，至少不中断
        matches = _FALLBACK.findall(str(text))
        return matches[-1].upper() if matches else None


def _newest(paths):
    """按修改时间取最新，同一时间粒度下用文件名兜底，保证结果确定。"""
    return sorted(paths, key=lambda p: (p.stat().st_mtime_ns, p.name))[-1]


_DIR_PATTERNS = ("prediction__*.json", "predictions.json", "prediction_*.json")


def _resolve_prediction_file(path: str):
    """接受三种写法：具体文件、目录（自动找最新预测）、通配符。

    目录下优先找 ``prediction__*.json``（模块 ``predict.py`` 的产物），
    其次 ``predictions.json``（``ircot/results/<run>/`` 归档的写法）。
    """
    target = layout.resolve(path)
    if target.is_dir():
        for pattern in _DIR_PATTERNS:
            candidates = list(target.glob(pattern))
            if candidates:
                return _newest(candidates)
        found = [p for p in target.rglob("*.json") if "prediction" in p.name.lower()]
        if found:
            return _newest(found)
        raise FileNotFoundError(
            f"{target} 下没有预测文件（先在 ircot/ 下跑 nor_qa predict，或指向 results/ 归档）")
    if any(char in str(path) for char in "*?["):
        candidates = list(target.parent.glob(target.name))
        if not candidates:
            # 通配符出现在目录部分时（如 ircot/results/*/predictions.json），从仓库根再匹配一次
            try:
                candidates = [p for p in layout.ROOT.glob(str(path)) if p.is_file()]
            except (ValueError, OSError):
                candidates = []
        if candidates:
            return _newest(candidates)
        raise FileNotFoundError(f"没有匹配 {path} 的文件；已在 {target.parent} 与仓库根各试一次")
    if not target.is_file():
        raise FileNotFoundError(
            f"找不到 IRCoT prediction 文件：{target}（先按 ircot/README.md 跑 nor_qa predict）")
    return target


class IrcotPredictions:
    kind = "predictions"

    def __init__(self, path: str):
        self.file = _resolve_prediction_file(path)
        payload = json.loads(self.file.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"{self.file} 应当是 {{qid: 文本}} 的字典")
        self.by_row: dict[int, str] = {}
        for qid, text in payload.items():
            tail = re.search(r"(\d+)$", str(qid))
            if tail:
                self.by_row[int(tail.group(1))] = str(text)
        if not self.by_row:
            raise ValueError(f"{self.file} 里没有可识别的 question_id")
        self.fingerprint = layout.sha256_file(self.file)

    def run(self, question: Question, params: dict[str, Any]) -> StageOutcome:
        text = self.by_row.get(question.row)
        if text is None:
            return StageOutcome(stage="ircot", kind="reasoner", ok=False, status="error",
                                errors=[f"prediction 里没有第 {question.row} 题"])
        answer = normalise_choice(text)
        return StageOutcome(
            stage="ircot", kind="reasoner", ok=True, status="ok",
            paths=[Path(path_id="ircot_0", reasoning=text, answer=answer,
                        prompt_id=PROMPT_ID, stage="ircot")],
            answer=answer,
            confidence={"top1_share": 1.0, "n": 1},
            tokens={}, calls=1, cost_known=False,
            extra={"source": "ircot_predictions", "file": str(self.file)},
        )


class IrcotPlugin:
    name = "ircot"
    kind = "reasoner"

    def __init__(self, cfg: dict, ctx):
        source = cfg.get("source") or {}
        kind = source.get("kind", "predictions")
        if kind != "predictions":
            raise ValueError(
                "ircot 插件目前只支持 source.kind='predictions'；"
                "新跑实验请先在 ircot/ 下执行 runner.py nor_qa ... predict")
        self.impl = IrcotPredictions(source["path"])

    def run(self, question: Question, params: dict[str, Any], ctx) -> StageOutcome:
        outcome = self.impl.run(question, params)
        outcome.stage = params.get("stage_id", "ircot")
        return outcome
