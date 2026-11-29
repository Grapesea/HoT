"""Score the saved greedy and sampled responses with identical final-answer parsing."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .parser import POLICY, TargetChoiceParser


def vote(paths):
    counts = Counter(p["answer"] for p in paths if p["answer"] is not None)
    winners = [key for key, count in counts.items() if count == max(counts.values())]
    return {
        "counts": dict(counts),
        "answer": winners[0] if len(winners) == 1 else None,
        "tie": len(winners) > 1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, help="Write a separate summary when auditing a parser change")
    args = parser.parse_args()
    base = args.run
    config_file = base / "config.json"
    conf = json.loads(config_file.read_text())
    checksum = hashlib.sha256(config_file.read_bytes()).hexdigest()
    prompts = (base / "prompts.json").read_bytes()
    if hashlib.sha256(prompts).hexdigest() != conf["prompts_sha256"]:
        raise ValueError("Changed prompts")
    prompt_rows = json.loads(prompts)
    if [q["index"] for q in prompt_rows] != conf["indices"] or len(set(conf["indices"])) != len(prompt_rows):
        raise ValueError("Prompt indices differ from the configured question list")
    parsers = {q["index"]: TargetChoiceParser(q["prompt"]) for q in prompt_rows}
    data = Path(conf["data"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != conf["data_sha256"]:
        raise ValueError("Changed dataset")
    items = [json.loads(line) for line in data.splitlines() if line.strip()]
    by_question = {idx:{} for idx in conf["indices"]}
    max_k = max(conf["cutoffs"])
    audit = Counter()
    reasons = {"greedy": Counter(), "sampled": Counter()}
    length_capped = set()
    nprompt = Counter()
    for shard,gpu in enumerate(conf["physical_gpus"]):
        for line in (base / f"paths_gpu{gpu}.jsonl").read_text().splitlines():
            row = json.loads(line)
            idx,j = row["index"],row["sample"]
            if (row["config_sha256"] != checksum or row["physical_gpu"] != gpu or
                idx not in conf["indices"][shard::2] or j in by_question[idx] or j not in range(-1,max_k)):
                raise ValueError("Duplicate, mismatched shard, or incompatible response")
            decision = parsers[idx].parse(row["text"], row["finish_reason"])
            ans = decision.answer
            method = "greedy" if j<0 else "sampled"
            reasons[method][decision.reason] += 1
            if row["finish_reason"] == "length":
                length_capped.add((idx,j))
            audit[method+"_responses"] += 1
            audit[method+"_truncated"] += row["finish_reason"] == "length"
            audit[method+"_unparsed"] += ans is None
            nprompt[(idx,row["prompt_tokens"])] += 1
            by_question[idx][j] = {"answer":ans, "tokens":row["output_tokens"], "reason":decision.reason}
    totals = {m:{"correct":0,"ties":0,"no_valid_votes":0,"output_tokens":0,
                 "greedy_wrong_to_correct":[],"greedy_correct_to_wrong":[]} for m in ["greedy",*(str(k) for k in conf["cutoffs"])]}
    complete_only = Counter()
    earliest_tie = Counter()
    cases = []
    for idx,paths in by_question.items():
        if set(paths) != set(range(-1,max_k)) or sum(i==idx for i,_ in nprompt)!=1:
            raise ValueError(f"Incomplete results or prompt mismatch for question {idx}")
        gold = items[idx]["correct"]
        greedy = paths[-1]["answer"]
        case = {"index":idx, "gold":gold,"greedy":greedy,"samples":[paths[j]["answer"] for j in range(max_k)],
                "greedy_parse_reason": paths[-1]["reason"],
                "sample_parse_reasons": [paths[j]["reason"] for j in range(max_k)], "votes":{}}
        for m,stat in totals.items():
            seq = [paths[-1]] if m=="greedy" else [paths[j] for j in range(int(m))]
            result = vote(seq)
            ids = [-1] if m=="greedy" else range(int(m))
            stopped_paths = [paths[j] for j in ids if (idx,j) not in length_capped]
            complete_only[m] += vote(stopped_paths)["answer"] == gold
            stat["output_tokens"] += sum(p["tokens"] for p in seq)
            # With equal maxima, Counter keeps the first observed answer in insertion order.
            alternative = max(result["counts"], key=result["counts"].get, default=None)
            earliest_tie[m] += alternative == gold
            stat["correct"] += result["answer"] == gold
            stat["ties"] += result["tie"]
            stat["no_valid_votes"] += not result["counts"]
            if greedy != gold and result["answer"] == gold:
                stat["greedy_wrong_to_correct"].append(idx)
            if greedy == gold and result["answer"] != gold:
                stat["greedy_correct_to_wrong"].append(idx)
            case["votes"][m] = result
        cases.append(case)
    for stat in totals.values():
        stat["accuracy"] = stat["correct"]/len(cases)
    summary = {"questions":len(cases), "audit":dict(audit),"metrics":totals,
               "parser_policy": POLICY, "parse_reasons": reasons,
               "parser_sha256": hashlib.sha256(Path(__file__).with_name("parser.py").read_bytes()).hexdigest(),
               "correct_with_all_length_capped_paths_excluded":dict(complete_only),
               "correct_with_ties_broken_by_first_sample":dict(earliest_tie),
               "ties":"abstain","config_sha256":checksum,"cases":cases}
    out = args.output if args.output is not None else base / "summary.json"
    content = json.dumps(summary,ensure_ascii=False,indent=2) + "\n"
    if out.exists() and out.read_text() != content:
        raise ValueError("Existing different summary")
    if not out.exists():
        with out.open("x",encoding="utf-8") as f:
            f.write(content)
    print(json.dumps({k:v for k,v in summary.items() if k!="cases"},ensure_ascii=False))


if __name__=="__main__":
    main()
