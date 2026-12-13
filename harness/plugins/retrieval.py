"""第 4 个模块（检索增强 / IRCoT）的插槽。

现在只有一个 ``NullRetriever``：返回空片段，管线照常跑。组员交付后，
把 ``NullRetriever.run`` 换成真实检索即可，**不需要改动 policy / runner / eval**。

接入清单（三件事）：

1. 实现 ``Passage`` 列表：``Passage(text=..., source=..., score=...)``；
2. ``run()`` 返回 ``StageOutcome(kind="retriever", extra={"passages": [...]})``；
3. 在 policy 里把 ``retrieval`` 放在生成阶段之前。Runner 会把片段通过
   ``params["context"]`` 注入后续阶段，``SelfConsistencyPlugin`` 的 live 模式
   会把它拼进提示词（``Reference notes: ...``）。

注意：AQuA 是纯算术题，没有外部知识语料。若做成 IRCoT，建议检索的是
**相似题与解法模板**，索引只能来自 dev 集，绝不能用 test 的 rationale（数据泄漏）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..contracts import Question, StageOutcome


@dataclass
class Passage:
    text: str
    source: str = ""
    score: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


class NullRetriever:
    """占位实现：不检索任何东西，让管线在缺第 4 个模块时也能跑完整。"""

    name = "retrieval"
    kind = "retriever"

    def __init__(self, cfg: dict | None = None, ctx=None):
        self.cfg = cfg or {}

    def run(self, question: Question, params: dict[str, Any], ctx) -> StageOutcome:
        return StageOutcome(
            stage=params.get("stage_id", "retrieval"),
            kind="retriever",
            ok=True,
            status="ok",
            paths=[],
            extra={"passages": [], "implemented": False,
                   "note": "NullRetriever：第 4 个模块尚未接入"},
        )
