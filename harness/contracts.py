"""统一数据契约。

字段命名刻意与 ``verifier`` 模块对齐（``path_id/prompt_id/reasoning/answer`` 与
``{id, question, options}``），这样 Verifier 的库接口和 CLI 都能零改动吃进 harness 的数据。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from math import log2
from typing import Any, Protocol


@dataclass(frozen=True)
class Question:
    """一道题。``gold`` 只在评估层使用，绝不进入提示词或 Verifier 输入。"""

    id: str
    text: str
    options: dict[str, str] | None = None
    gold: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def row(self) -> int:
        """原始数据集里的行号，回放时用来对齐存档结果。"""
        return int(self.meta.get("row", -1))

    @property
    def letters(self) -> tuple[str, ...]:
        return tuple(sorted(self.options)) if self.options else ()

    def to_verifier(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"id": self.id, "question": self.text}
        if self.options:
            payload["options"] = dict(self.options)
        return payload


@dataclass
class Path:
    """一条候选推理路径。"""

    path_id: str
    reasoning: str = ""
    answer: str | None = None
    prompt_id: str = ""
    stage: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_verifier(self) -> dict[str, Any]:
        return {
            "path_id": self.path_id,
            "prompt_id": self.prompt_id,
            "reasoning": self.reasoning,
            "answer": self.answer,
        }

    def summary(self) -> dict[str, Any]:
        """轨迹里保存的轻量视图：不塞全文，只留可核对的信息。"""
        return {
            "path_id": self.path_id,
            "answer": self.answer,
            "score": self.meta.get("path_score"),
            "chars": len(self.reasoning),
            "tokens": self.meta.get("tokens"),
        }


@dataclass
class StageOutcome:
    """一个阶段的产出。插件之间只通过这个对象交流。"""

    stage: str
    kind: str = ""  # reasoner | scorer | debater | retriever
    ok: bool = True
    status: str = "ok"  # ok | no_valid_path | empty_reasoning | invalid_score | error | skipped
    paths: list[Path] = field(default_factory=list)
    answer: str | None = None
    confidence: dict[str, Any] = field(default_factory=dict)
    tokens: dict[str, int] = field(default_factory=dict)
    calls: int = 0
    latency_ms: int = 0
    errors: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    # 回放存档、mock 评分这类阶段拿不到真实 token，必须显式声明，避免成本表失真
    cost_known: bool = True

    def total_tokens(self) -> int:
        # 注意：tokens 里可能同时有 prompt/completion/total，直接求和会翻倍
        if self.tokens.get("total"):
            return int(self.tokens["total"])
        return int(self.tokens.get("prompt", 0)) + int(self.tokens.get("completion", 0))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "stage": self.stage,
            "kind": self.kind,
            "ok": self.ok,
            "status": self.status,
            "answer": self.answer,
            "confidence": self.confidence,
            "tokens": self.tokens,
            "calls": self.calls,
            "latency_ms": self.latency_ms,
            "errors": self.errors,
            "extra": self.extra,
            "cost_known": self.cost_known,
            "paths": [p.summary() for p in self.paths],
        }
        return payload


@dataclass
class HarnessResult:
    """一道题的最终结果与完整决策轨迹。"""

    id: str
    answer: str | None
    source: str
    gold: str | None = None
    stages: list[dict[str, Any]] = field(default_factory=list)
    fallbacks: list[str] = field(default_factory=list)
    total_tokens: int = 0
    total_calls: int = 0
    elapsed_ms: int = 0
    cost_known: bool = True

    @property
    def correct(self) -> bool:
        return self.answer is not None and self.answer == self.gold

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "gold": self.gold,
            "answer": self.answer,
            "source": self.source,
            "correct": self.correct,
            "stages": self.stages,
            "fallbacks": self.fallbacks,
            "total_tokens": self.total_tokens,
            "total_calls": self.total_calls,
            "elapsed_ms": self.elapsed_ms,
            "cost_known": self.cost_known,
        }


def vote(paths: list[Path]) -> dict[str, Any]:
    """等权多数投票，并列即弃权（返回 ``answer=None``）。

    与 ``self_consistency.score.vote`` 的语义保持一致：解析失败的路径不计数，
    并列时按弃权处理（计为错误），这样回放才能复现存档的 85.83% / 87.40%。
    """
    answers = [p.answer for p in paths if p.answer]
    counts = Counter(answers)
    if not counts:
        return {"counts": {}, "answer": None, "tie": False, "top1_share": 0.0,
                "entropy": 0.0, "n": 0}
    top = max(counts.values())
    winners = [a for a, c in counts.items() if c == top]
    total = len(answers)
    probs = [c / total for c in counts.values()]
    return {
        "counts": dict(counts),
        "answer": winners[0] if len(winners) == 1 else None,
        "tie": len(winners) > 1,
        "top1_share": top / total,
        "entropy": -sum(p * log2(p) for p in probs),
        "n": total,
    }


def majority_at_least_two(answers: list[str | None]) -> str | None:
    """Debate 模块的多数规则：同一选项至少 2 票才成立（3 个角色）。"""
    counts = Counter(a for a in answers if a)
    if not counts:
        return None
    for answer, count in counts.items():
        if count >= 2:
            return answer
    return None


class Plugin(Protocol):
    """插件的最小接口。四个语义角色（Reasoner/Scorer/Debater/Retriever）都实现它。

    Runner 会在 ``params`` 里注入两个键：
      - ``paths``：上一步产出的候选路径（scorer / debater 用）
      - ``context``：检索阶段产出的外部知识片段（retriever 之后的阶段用）
    """

    name: str
    kind: str

    def run(self, question: Question, params: dict[str, Any], ctx: Any) -> StageOutcome: ...
