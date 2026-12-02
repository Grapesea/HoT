"""Recompute the before/after vote comparison from the archived answers."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs/test_both"


def read(path):
    return json.loads(path.read_text())


def tally(answers):
    assert len(answers) == 3
    votes = Counter()
    for answer in answers:
        last = answer["content"].rstrip().split("\n")[-1].strip().strip("*").strip()
        match = re.fullmatch(r"FINAL:\s*([A-E])\.?", last, re.I)
        choice = match[1].upper() if match else None
        assert choice == answer["choice"]
        if choice:
            votes[choice] += 1
    return next((k for k, n in votes.items() if n >= 2), None)


def summarize(budget):
    folder = RUN / str(budget)
    paths = sorted(folder.glob("item_*.json"))
    assert len(paths) == 254
    first_correct = final_correct = gained = lost = missing = 0
    usage = Counter()
    for i, path in enumerate(paths):
        row = read(path)
        assert row["row"] == i and path.name == f"item_{i:04d}.json"
        first, final = map(tally, row["rounds"])
        assert (first, final) == (row["first_vote"], row["final_vote"])
        gold = row["gold"]
        first_correct += first == gold
        final_correct += final == gold
        gained += first != gold and final == gold
        lost += first == gold and final != gold
        missing += final is None
        for answers in row["rounds"]:
            for answer in answers:
                usage.update(answer["usage"])
    expected = dict(total=len(paths), first_vote_correct=first_correct,
                    final_vote_correct=final_correct, final_vote_accuracy=final_correct/len(paths),
                    no_final_majority=missing, prompt_tokens=usage["prompt_tokens"],
                    completion_tokens=usage["completion_tokens"])
    assert expected == read(folder / "summary.json")
    print(f"{budget}: {first_correct} -> {final_correct} / {len(paths)}; "
          f"gained={gained}, lost={lost}, no_final_majority={missing}")


if __name__ == "__main__":
    config = read(RUN / "config.json")
    assert hashlib.sha256((ROOT / "run_test_both.py").read_bytes()).hexdigest() == config["runner_sha256"]
    for budget in config["budgets"]:
        summarize(budget)
