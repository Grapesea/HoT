"""AQuA 数据层：把原始 jsonl 归一化成统一的 ``Question``。

原始格式（``aqua-*-26b64ed.json``，每行一个对象）：

    {"question": "...", "options": ["A)21", "B)30", ...], "rationale": "...", "correct": "D"}

Verifier 模块要的是 ``{"id", "question", "options": {"A": "21", ...}}``，
所以这里必须把 ``"A)21"`` 拆成键值对，否则它的 ``format_question`` 会把选项拼错。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..contracts import Question

_OPTION = re.compile(r"^\s*\(?([A-Ea-e])\s*[.)、:]\s*(.*)$", re.S)


def normalise_options(raw: list[str] | dict[str, str]) -> dict[str, str]:
    """``["A)21", ...]`` 或 ``{"A": "21"}`` → ``{"A": "21", ...}``。"""
    if isinstance(raw, dict):
        return {str(k).strip().upper(): str(v).strip() for k, v in raw.items()}
    options: dict[str, str] = {}
    for index, item in enumerate(raw):
        text = str(item).strip()
        match = _OPTION.match(text)
        if match:
            options[match.group(1).upper()] = match.group(2).strip()
        else:  # 没有字母前缀时按位置补齐，保证下游拿得到 5 个键
            options[chr(ord("A") + index)] = text
    return options


def load(path: str | Path, split: str = "test") -> list[Question]:
    rows = [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    questions: list[Question] = []
    for index, line in enumerate(rows):
        row = json.loads(line)
        options = normalise_options(row.get("options") or [])
        questions.append(Question(
            id=f"aqua_{split}_{index:04d}",
            text=row["question"].strip(),
            options=options or None,
            gold=(row.get("correct") or "").strip().upper() or None,
            meta={"row": index, "split": split, "rationale": row.get("rationale", "")},
        ))
    return questions


def load_repo(split: str = "test") -> list[Question]:
    from .. import layout

    target = layout.AQUA_TEST if split == "test" else layout.AQUA_DEV
    return load(layout.resolve(target), split=split)
