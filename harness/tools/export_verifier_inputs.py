"""把候选数据转换成 verifier 模块能直接吃的 JSONL。

verifier 的输入格式（见 ``verifier/verifier/__main__.py``）：

```json
{"question": {"id": "...", "question": "...", "options": {"A": "..."}},
 "paths": [{"path_id": "...", "prompt_id": "...", "reasoning": "...", "answer": "D"}]}
```

两个来源：

- ``sc``：读 ``self-consistency/exports/sc_test_n10_candidates.jsonl``（``id/question/options/paths`` 结构）；
- ``debate``：读 debate 存档的最后一轮三条完整回答，题干与选项从 AQuA 数据集按行号取。

输出的 candidates **不含 gold**，标签单独写到一个文件，避免数据泄漏。

用法：

    python -m harness.tools.export_verifier_inputs sc \\
        --path self-consistency/exports/sc_test_n10_candidates.jsonl --out verifier/exports

    python -m harness.tools.export_verifier_inputs debate \\
        --path Multi-Agent-Debate/runs/test_both/2048 --out verifier/exports
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .. import datasets, layout


def _verifier_question(question) -> dict:
    payload = {"id": question.id, "question": question.text}
    if question.options:
        payload["options"] = dict(question.options)
    return payload


def _write(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows) if isinstance(rows, list) else 0


def from_self_consistency(candidates_path: str, out_dir: Path, split: str) -> dict:
    questions = {q.id: q for q in datasets.aqua.load_repo(split)}
    source = layout.resolve(candidates_path)
    candidates, labels = [], []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        question = questions.get(row.get("id"))
        if question is None:
            raise KeyError(f"数据集里没有 {row.get('id')}")
        paths = [
            {"path_id": item.get("path_id"), "prompt_id": item.get("prompt_id"),
             "reasoning": item.get("reasoning", ""), "answer": item.get("answer")}
            for item in row.get("paths", [])
        ]
        candidates.append({"question": _verifier_question(question), "paths": paths})
        labels.append({"id": question.id, "answer": question.gold})
    return {
        "candidates": _write(out_dir / "candidates_sc10.jsonl", candidates),
        "labels": _write(out_dir / "labels_sc10.jsonl", labels),
    }


def from_debate(archive_path: str, out_dir: Path, split: str, rounds: int) -> dict:
    questions = datasets.aqua.load_repo(split)
    root = layout.resolve(archive_path)
    candidates, labels = [], []
    for question in questions:
        path = root / f"item_{question.row:04d}.json"
        if not path.exists():
            raise FileNotFoundError(f"缺少 debate 存档：{path}")
        row = json.loads(path.read_text(encoding="utf-8"))
        history = row.get("rounds") or []
        if not history:
            raise ValueError(f"{path} 没有对话轮次")
        index = min(max(rounds, 1), len(history)) - 1
        paths = [
            {"path_id": f"debate_r{index + 1}_role{role + 1}",
             "prompt_id": f"debate_{root.name}_role{role + 1}",
             "reasoning": record.get("content", ""),
             "answer": record.get("choice")}
            for role, record in enumerate(history[index])
        ]
        candidates.append({"question": _verifier_question(question), "paths": paths})
        labels.append({"id": question.id, "answer": question.gold})
    return {
        "candidates": _write(out_dir / "candidates_debate.jsonl", candidates),
        "labels": _write(out_dir / "labels_debate.jsonl", labels),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=("sc", "debate"))
    parser.add_argument("--path", required=True, help="SC 候选文件或 debate 存档目录")
    parser.add_argument("--out", default="verifier/exports")
    parser.add_argument("--split", default="test")
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args(argv)

    out_dir = layout.resolve(args.out)
    if args.source == "sc":
        stats = from_self_consistency(args.path, out_dir, args.split)
    else:
        stats = from_debate(args.path, out_dir, args.split, args.rounds)
    print(json.dumps({**stats, "out": str(out_dir)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
