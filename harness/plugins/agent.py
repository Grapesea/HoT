"""通用交互式 Agent：单次生成答案与可展示的模型推理轨迹。

该插件面向任意输入问题：

- 有 A-E 选项时，要求模型最后一行输出 ``FINAL: <选项>``；
- 无选项时，要求模型最后一行输出 ``FINAL: <答案>``。

Qwen3 的思考内容通过后端返回的 ``reasoning`` 字段保留，CLI 可将其原样展示。
"""
from __future__ import annotations

import re
from typing import Any

from ..contracts import Path, Question, StageOutcome


_FINAL = re.compile(r"^\s*(?:\*\*)?FINAL\s*:\s*(.+?)(?:\*\*)?\s*$", re.I | re.M)
_CHOICE = re.compile(r"^\s*\(?([A-E])\)?(?:\s*[.)、:]|\s*$)", re.I)


def parse_agent_answer(text: str, options: dict[str, str] | None) -> str | None:
    """读取模型最后一条 ``FINAL:`` 声明，并对选择题做白名单校验。"""
    matches = list(_FINAL.finditer(text or ""))
    if not matches:
        return None
    value = matches[-1].group(1).strip().strip("*` ").strip()
    if not value:
        return None
    if options:
        match = _CHOICE.match(value)
        if not match:
            return None
        answer = match.group(1).upper()
        return answer if answer in options else None
    return value


def build_prompt(question: Question) -> tuple[str, str]:
    if question.options:
        option_lines = "\n".join(
            f"{letter}) {text}" for letter, text in sorted(question.options.items())
        )
        user = f"问题：\n{question.text}\n\n选项：\n{option_lines}"
        system = (
            "你是严谨的数学与逻辑推理助手。先逐步分析并检查关键假设，再给出简明结论。"
            "最后一行必须是且只能是 FINAL: <A-E 中的一个选项>。"
        )
    else:
        user = f"问题：\n{question.text}"
        system = (
            "你是严谨的推理助手。先逐步分析并检查关键假设，再给出简明结论。"
            "最后一行必须以 FINAL: 开头并给出最终答案。"
        )
    return system, user


class AgentLive:
    kind = "live"

    def __init__(self, backend, cfg: dict[str, Any]):
        if backend is None:
            raise ValueError("agent live 模式需要配置模型后端")
        self.backend = backend
        self.cfg = cfg

    def run(self, question: Question, params: dict[str, Any]) -> StageOutcome:
        system, user = build_prompt(question)
        reply = self.backend.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=float(params.get("temperature", self.cfg.get("temperature", 0.2))),
            top_p=float(params.get("top_p", self.cfg.get("top_p", 0.95))),
            max_tokens=int(params.get("max_tokens", self.cfg.get("max_tokens", 4096))),
            enable_thinking=bool(params.get("enable_thinking",
                                           self.cfg.get("enable_thinking", True))),
        )
        content = str(reply.get("text") or "").strip()
        reasoning = str(reply.get("reasoning") or "").strip()
        answer = parse_agent_answer(content, question.options)
        usage = reply.get("usage") or {}
        total = int(usage.get("total_tokens") or 0)
        path = Path(
            path_id="agent_00",
            reasoning=reasoning or content,
            answer=answer,
            prompt_id="interactive_agent_v1",
            stage="agent",
            meta={
                "tokens": usage.get("completion_tokens"),
                "reasoning_chars": len(reasoning),
                "finish_reason": reply.get("finish_reason"),
            },
        )
        return StageOutcome(
            stage="agent",
            kind="reasoner",
            ok=answer is not None,
            status="ok" if answer is not None else "no_answer",
            paths=[path],
            answer=answer,
            tokens={
                "prompt": int(usage.get("prompt_tokens") or 0),
                "completion": int(usage.get("completion_tokens") or 0),
                "total": total,
            },
            calls=1,
            latency_ms=int(reply.get("latency_ms") or 0),
            errors=[] if answer is not None else ["模型回答中未找到有效的 FINAL 行"],
            extra={
                "source": "live",
                "model": reply.get("model"),
                "reasoning": reasoning,
                "content": content,
                "finish_reason": reply.get("finish_reason"),
            },
            cost_known=total > 0,
        )


class AgentPlugin:
    name = "agent"
    kind = "reasoner"

    def __init__(self, cfg: dict, ctx):
        kind = cfg.get("kind", "live")
        if kind != "live":
            raise ValueError(f"未知 agent.kind：{kind}")
        self.impl = AgentLive(ctx.backend, cfg)

    def run(self, question: Question, params: dict[str, Any], ctx) -> StageOutcome:
        outcome = self.impl.run(question, params)
        outcome.stage = params.get("stage_id", "agent")
        return outcome
