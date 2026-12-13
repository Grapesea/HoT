"""多来源答案对照分析：谁对谁错、分歧时听谁的、集成上限在哪。

把各模块在**同一批题**上的答案对齐后，回答三个报告里最常被问到的问题：

1. 各方法的错误是否相关（分歧率、分歧时谁更常对）；
2. 任意路由/集成的**理论上限**（oracle union，至少一方答对的题数）；
3. 当前集成距离上限还有多少。

用法：

    python -m harness.tools.analyze_sources
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from .. import datasets, layout


def _majority(answers):
    values = [a for a in answers if a]
    if not values:
        return None
    counts = Counter(values)
    top = max(counts.values())
    winners = [a for a, n in counts.items() if n == top]
    return winners[0] if len(winners) == 1 else None


def load_sources() -> dict[str, dict[str, str | None]]:
    """四个可离线复现的来源：SC@10 / SC@40 / IRCoT / Debate(2048)。"""
    root = layout.ROOT
    sources: dict[str, dict[str, str | None]] = {}

    for n, name in ((10, "sc10"), (40, "sc40")):
        path = root / "self-consistency" / "exports" / f"sc_test_n{n}_candidates.jsonl"
        if not path.exists():
            continue
        answers = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            answers[row["id"]] = _majority([p.get("answer") for p in row["paths"]])
        sources[name] = answers

    ircot = root / "ircot" / "results" / "aqua_test254" / "predictions.json"
    if ircot.exists():
        from ..plugins.ircot import normalise_choice

        payload = json.loads(ircot.read_text(encoding="utf-8"))
        answers = {}
        for qid, text in payload.items():
            tail = str(qid).rsplit("-", 1)[-1]
            if tail.isdigit():
                answers[f"aqua_test_{int(tail):04d}"] = normalise_choice(text)
        sources["ircot"] = answers

    from ..contracts import majority_at_least_two

    debate_dir = root / "Multi-Agent-Debate" / "runs" / "test_both" / "2048"
    if debate_dir.is_dir():
        answers = {}
        for item in sorted(debate_dir.glob("item_*.json")):
            row = json.loads(item.read_text(encoding="utf-8"))
            rounds = row.get("rounds") or []
            if not rounds:
                continue
            answers[f"aqua_test_{int(row['row']):04d}"] = majority_at_least_two(
                [r.get("choice") for r in rounds[-1]])
        sources["debate"] = answers
    return sources


def analyse(sources: dict[str, dict[str, str | None]]) -> dict:
    gold = {q.id: q.gold for q in datasets.aqua.load_repo("test")}
    names = [n for n in ("sc10", "sc40", "ircot", "debate") if n in sources]
    ids = [i for i in gold if all(i in sources[n] for n in names)]

    report: dict = {"questions": len(ids), "sources": {}}
    for name in names:
        correct = sum(1 for i in ids if sources[name][i] == gold[i])
        answered = sum(1 for i in ids if sources[name][i] is not None)
        report["sources"][name] = {
            "correct": correct,
            "accuracy": round(correct / len(ids), 4),
            "answered": answered,
            "coverage": round(answered / len(ids), 4),
        }

    report["pairwise"] = {}
    for a, b in combinations(names, 2):
        agree = [i for i in ids if sources[a][i] == sources[b][i]]
        disagree = [i for i in ids if sources[a][i] != sources[b][i]]
        a_right = sum(1 for i in disagree if sources[a][i] == gold[i])
        b_right = sum(1 for i in disagree if sources[b][i] == gold[i])
        report["pairwise"][f"{a}|{b}"] = {
            "agreement": round(len(agree) / len(ids), 4),
            "disagree": len(disagree),
            f"{a}_right_when_disagree": a_right,
            f"{b}_right_when_disagree": b_right,
        }

    oracle = sum(1 for i in ids if any(sources[n][i] == gold[i] for n in names))
    best_single = max(report["sources"][n]["correct"] for n in names)
    report["oracle_union"] = {
        "at_least_one_correct": oracle,
        "accuracy": round(oracle / len(ids), 4),
        "best_single": best_single,
        "headroom_over_best_single": oracle - best_single,
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=None, help="把结果写成 JSON")
    args = parser.parse_args(argv)

    report = analyse(load_sources())
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())