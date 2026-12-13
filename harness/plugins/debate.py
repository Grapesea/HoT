"""Multi-Agent Debate 插件：3 个角色 × N 轮，最后按「至少 2 票」取多数。

协议常量逐字复刻自 ``Multi-Agent-Debate/run_test_both.py``（PR #1 已合入 main），
只在两处做了替换：

1. 不复用它的 ``generate()``——那里写死了 ``127.0.0.1:18080``，且模块顶层 ``import fcntl``
   在 Windows 上直接失败；
2. 生成统一走 harness 的 backend，便于换服务、换机器、加缓存。

协议一致性由 ``tests/test_debate_protocol.py`` 用存档记录做回归。
"""
from __future__ import annotations

import json
import re
from typing import Any

from .. import layout
from ..contracts import Path, Question, StageOutcome, majority_at_least_two

# ---- 以下常量与 Multi-Agent-Debate/run_test_both.py 保持一致 ----
ROLES = ("Solve directly.", "Check units and assumptions.", "Check the options independently.")
INSTRUCTION = "Give a short justification. End with a separate line: FINAL: A (use your chosen letter)."
REVIEW = "Recheck the arguments and give your own answer. " + INSTRUCTION
EXCERPT_BYTES = 540
_FINAL = re.compile(r"FINAL:\s*([A-E])\.?", re.I)


def excerpt(text: str) -> str:
    raw = text.encode()
    if len(raw) <= EXCERPT_BYTES:
        return text
    half = EXCERPT_BYTES // 2
    return raw[:half].decode(errors="ignore") + "\n[...]\n" + raw[-half:].decode(errors="ignore")


def parse_final(text: str) -> str | None:
    last = text.rstrip().split("\n")[-1].strip().strip("*").strip()
    match = _FINAL.fullmatch(last)
    return match.group(1).upper() if match else None


def prompt_round1(question: str, role: int) -> list[dict]:
    return [
        {"role": "system", "content": ROLES[role] + " " + INSTRUCTION},
        {"role": "user", "content": question},
    ]


def prompt_round2(question: str, role: int, first: list[dict]) -> list[dict]:
    peers = "\n\n".join(
        f"Peer {k + 1}: " + excerpt(peer["content"])
        for k, peer in enumerate(first) if k != role
    )
    return [
        {"role": "system", "content": ROLES[role] + " " + INSTRUCTION},
        {"role": "user", "content": question},
        {"role": "assistant", "content": excerpt(first[role]["content"])},
        {"role": "user", "content": peers + "\n\n" + REVIEW},
    ]


class DebateArchive:
    """回放 ``Multi-Agent-Debate/runs/test_both/<budget>/item_XXXX.json``。"""

    kind = "archive"

    def __init__(self, root: str, budget: int = 1024):
        self.root = layout.resolve(root) / str(budget)
        if not self.root.is_dir():
            raise FileNotFoundError(f"找不到 debate 存档目录：{self.root}")
        self.budget = budget

    def run(self, question: Question, params: dict[str, Any]) -> StageOutcome:
        path = self.root / f"item_{question.row:04d}.json"
        if not path.exists():
            return StageOutcome(stage="debate", kind="debater", ok=False, status="error",
                                errors=[f"缺少存档 {path.name}"])
        row = json.loads(path.read_text(encoding="utf-8"))
        rounds = row.get("rounds") or []
        if not rounds:
            return StageOutcome(stage="debate", kind="debater", ok=False, status="error",
                                errors=["存档没有对话轮次"])
        wanted = int(params.get("rounds", len(rounds)))
        index = min(max(wanted, 1), len(rounds)) - 1
        records = rounds[index]
        paths = [
            Path(
                path_id=f"debate_{self.budget}_r{index + 1}_role{role + 1}",
                reasoning=record.get("content", ""),
                answer=record.get("choice"),
                prompt_id=f"debate_{self.budget}_role{role + 1}",
                stage="debate",
                meta={"tokens": (record.get("usage") or {}).get("completion_tokens")},
            )
            for role, record in enumerate(records)
        ]
        answer = majority_at_least_two([p.answer for p in paths])
        counts: dict[str, int] = {}
        for path in paths:
            if path.answer:
                counts[path.answer] = counts.get(path.answer, 0) + 1
        usage = {"prompt": 0, "completion": 0, "total": 0}
        # 一次 rounds 轮辩论的成本包含**此前所有轮**的调用，不能只算最后一轮
        for round_records in rounds[:index + 1]:
            for record in round_records:
                record_usage = record.get("usage") or {}
                usage["prompt"] += int(record_usage.get("prompt_tokens") or 0)
                usage["completion"] += int(record_usage.get("completion_tokens") or 0)
                usage["total"] += int(record_usage.get("total_tokens")
                                      or (int(record_usage.get("prompt_tokens") or 0)
                                          + int(record_usage.get("completion_tokens") or 0)))
        return StageOutcome(
            stage="debate", kind="debater", ok=True, paths=paths, answer=answer,
            confidence={"counts": counts, "top1_share": _share(paths),
                        "tie": answer is None, "n": len(paths)},
            tokens=usage, calls=len(records) * (index + 1),
            extra={"source": "archive", "budget": self.budget, "round": index + 1},
        )


def _share(paths: list[Path]) -> float:
    answers = [p.answer for p in paths if p.answer]
    if not answers:
        return 0.0
    return max(answers.count(a) for a in set(answers)) / len(answers)


class DebateLive:
    """真机多轮辩论。"""

    kind = "live"

    def __init__(self, backend):
        if backend is None:
            raise ValueError("live 模式需要配置后端")
        self.backend = backend

    def run(self, question: Question, params: dict[str, Any]) -> StageOutcome:
        rounds = int(params.get("rounds", 2))
        max_tokens = int(params.get("max_tokens", 1024))
        text = "\n".join([question.text, *[f"{k}) {v}" for k, v in sorted((question.options or {}).items())]])
        history: list[list[dict]] = []
        tokens = {"prompt": 0, "completion": 0, "total": 0}
        calls = 0
        for stage in range(rounds):
            records = []
            for role in range(len(ROLES)):
                messages = (prompt_round1(text, role) if stage == 0
                            else prompt_round2(text, role, history[0]))
                reply = self.backend.chat(messages, temperature=0.0,
                                          max_tokens=max_tokens, enable_thinking=False)
                usage = reply.get("usage") or {}
                tokens["prompt"] += int(usage.get("prompt_tokens") or 0)
                tokens["completion"] += int(usage.get("completion_tokens") or 0)
                tokens["total"] += int(usage.get("total_tokens") or 0)
                calls += 1
                records.append({"content": reply["text"],
                                "choice": parse_final(reply["text"])})
            history.append(records)
        final = history[-1]
        paths = [
            Path(path_id=f"debate_r{rounds}_role{role + 1}", reasoning=rec["content"],
                 answer=rec["choice"], prompt_id=f"debate_role{role + 1}", stage="debate")
            for role, rec in enumerate(final)
        ]
        answer = majority_at_least_two([p.answer for p in paths])
        return StageOutcome(stage="debate", kind="debater", ok=True, paths=paths,
                            answer=answer,
                            confidence={"top1_share": _share(paths),
                                        "tie": answer is None, "n": len(paths)},
                            tokens=tokens, calls=calls,
                            extra={"source": "live", "rounds": rounds})


class DebatePlugin:
    name = "debate"
    kind = "debater"

    def __init__(self, cfg: dict, ctx):
        self.cfg = cfg
        source = cfg.get("source") or {}
        kind = source.get("kind", "archive")
        budget = int(cfg.get("budget", 1024))
        if kind == "archive":
            self.impl = DebateArchive(source.get("path") or layout.DEBATE_ARCHIVE, budget)
        elif kind == "live":
            self.impl = DebateLive(ctx.backend)
        else:
            raise ValueError(f"未知 source.kind：{kind}")

    def run(self, question: Question, params: dict[str, Any], ctx) -> StageOutcome:
        outcome = self.impl.run(question, params)
        outcome.stage = params.get("stage_id", "debate")
        return outcome
