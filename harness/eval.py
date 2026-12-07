"""评测：准确率、成本、逐阶段归因、配对显著性。

逐阶段归因回答的是报告里最想知道的那个问题：
**哪个阶段把题改对了、哪个阶段把题改错了。**
"""
from __future__ import annotations

import json
from collections import Counter
from math import comb
from pathlib import Path
from typing import Any


def summarize(records: list[dict[str, Any]], name: str = "") -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"name": name, "questions": 0, "accuracy": None}

    correct = sum(1 for record in records if record.get("correct"))
    sources = Counter(record.get("source", "none") for record in records)
    stages: dict[str, dict[str, int]] = {}
    for record in records:
        gold = record.get("gold")
        for stage in record.get("stages", []):
            entry = stages.setdefault(stage["stage"], {
                "ran": 0, "skipped": 0, "answered": 0, "changed": 0,
                "fixed": 0, "broke": 0, "no_answer": 0, "errors": 0,
            })
            if stage.get("status") == "skipped":
                entry["skipped"] += 1
                continue
            entry["ran"] += 1
            if stage.get("status") == "error":
                entry["errors"] += 1
            answer, previous = stage.get("answer"), stage.get("answer_before")
            if answer is None:
                entry["no_answer"] += 1
                continue
            entry["answered"] += 1
            if previous is not None and answer != previous:
                entry["changed"] += 1
                if answer == gold:
                    entry["fixed"] += 1
                elif previous == gold:
                    entry["broke"] += 1

    tokens = sum(record.get("total_tokens") or 0 for record in records)
    calls = sum(record.get("total_calls") or 0 for record in records)
    fallbacks = [item for record in records for item in record.get("fallbacks", [])]
    return {
        "name": name,
        "questions": n,
        "correct": correct,
        "accuracy": correct / n,
        "sources": dict(sources),
        "stages": stages,
        "tokens": {"total": tokens, "per_question": (tokens / n) if tokens else None},
        "calls": {"total": calls, "per_question": (calls / n) if calls else None},
        "fallback_events": len(fallbacks),
        "fallback_kinds": dict(Counter(item.split("→")[0].strip() for item in fallbacks)),
        "cost_known": all(record.get("cost_known", True) for record in records),
        "cost_available": bool(tokens),
    }


def mcnemar(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    """McNemar 精确检验（双侧）。``pairs`` 为同一题在两个方案下是否答对。"""
    only_a = sum(1 for a, b in pairs if a and not b)
    only_b = sum(1 for a, b in pairs if not a and b)
    total = only_a + only_b
    if total == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0}
    tail = sum(comb(total, i) for i in range(min(only_a, only_b) + 1)) / 2 ** total
    return {"a_only": only_a, "b_only": only_b, "p_value": min(1.0, 2 * tail)}


def load_run(run_dir: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    run_dir = Path(run_dir)
    traces = run_dir / "traces.jsonl"
    if not traces.exists():
        raise FileNotFoundError(f"{traces} 不存在")
    records = [json.loads(line) for line in traces.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    return records, manifest


def compare_runs(run_a: str | Path, run_b: str | Path) -> dict[str, Any]:
    a_records, _ = load_run(run_a)
    b_records, _ = load_run(run_b)
    a_by_id = {record["id"]: record for record in a_records}
    b_by_id = {record["id"]: record for record in b_records}
    common = sorted(set(a_by_id) & set(b_by_id))
    if not common:
        raise ValueError("两次运行没有共同的题目")
    pairs = [(bool(a_by_id[i].get("correct")), bool(b_by_id[i].get("correct"))) for i in common]
    a_acc = sum(1 for a, _ in pairs if a) / len(pairs)
    b_acc = sum(1 for _, b in pairs if b) / len(pairs)
    test = mcnemar(pairs)
    a_tokens = sum(a_by_id[i].get("total_tokens") or 0 for i in common)
    b_tokens = sum(b_by_id[i].get("total_tokens") or 0 for i in common)
    return {
        "questions": len(common),
        "a": {"accuracy": a_acc, "tokens": a_tokens},
        "b": {"accuracy": b_acc, "tokens": b_tokens},
        "delta_accuracy": b_acc - a_acc,
        "delta_tokens": b_tokens - a_tokens,
        **test,
    }
