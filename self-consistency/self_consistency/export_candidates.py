"""Export the archived AQuA test candidates and check them against the SC run."""
import argparse
import hashlib
import json
from pathlib import Path

from .parser import TargetChoiceParser
from .score import vote


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def checked_bytes(path, expected):
    data = path.read_bytes()
    if sha256(data) != expected:
        # Git on Windows may check out tracked text files with CRLF.
        data = data.replace(b"\r\n", b"\n")
        if sha256(data) != expected:
            raise ValueError(f"Archive checksum mismatch: {path}")
    return data


def indexed(rows, expected, source):
    result = {row["index"]: row for row in rows}
    if len(result) != len(rows) or result.keys() != expected:
        raise ValueError(f"Duplicate, missing or unexpected question index in {source}")
    return result


def read_paths(run, config, checksum, prompts, n):
    paths = {idx: {} for idx in prompts}
    hashes = {}
    gpus = config["physical_gpus"]
    for shard, gpu in enumerate(gpus):
        file = run / f"paths_gpu{gpu}.jsonl"
        assigned = set(config["indices"][shard::len(gpus)])
        digest = hashlib.sha256()
        with file.open("rb") as source:
            for line in source:
                digest.update(line)
                row = json.loads(line)
                idx, sample = row["index"], row["sample"]
                if (row["config_sha256"] != checksum or row["physical_gpu"] != gpu
                        or idx not in assigned or sample not in range(-1, max(config["cutoffs"]))):
                    raise ValueError(f"Incompatible record in {file.name}: {idx=}, {sample=}")
                if not 0 <= sample < n:
                    continue
                if sample in paths[idx]:
                    raise ValueError(f"Duplicate sample: {idx=}, {sample=}")
                text, tokens = row["text"], row["output_tokens"]
                if not text.strip() or type(tokens) is not int or tokens < 0:
                    raise ValueError(f"Invalid text or token count: {idx=}, {sample=}")
                paths[idx][sample] = {
                    "path_id": f"sc_{sample:02d}",
                    "prompt_id": "sc_4shot_t14",
                    "reasoning": text,
                    "answer": prompts[idx].parse(text, row["finish_reason"]).answer,
                    "output_tokens": tokens,
                }
        hashes[file.name] = digest.hexdigest()
    return paths, hashes


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                   for row in rows).encode("utf-8")


def export(run, n, out):
    summary = json.loads((run / "summary.json").read_bytes())
    checksum = summary["config_sha256"]
    config = json.loads(checked_bytes(run / "config.json", checksum))
    if n not in config["cutoffs"]:
        raise ValueError(f"Choose an archived vote cutoff from {config['cutoffs']}")
    dataset = Path(__file__).resolve().parents[1] / "data" / "aqua-test-26b64ed.json"
    items = [json.loads(line) for line in checked_bytes(dataset, config["data_sha256"]).splitlines()]
    indices = set(range(254))
    if len(items) != 254 or sorted(config["indices"]) != list(range(254)):
        raise ValueError("Expected exactly the 254 AQuA test indices")
    prompt_rows = json.loads(checked_bytes(run / "prompts.json", config["prompts_sha256"]))
    prompts = {idx: TargetChoiceParser(row["prompt"])
               for idx, row in indexed(prompt_rows, indices, "prompts.json").items()}
    cases = indexed(summary["cases"], indices, "summary.json")
    paths, hashes = read_paths(run, config, checksum, prompts, n)

    candidates, labels = [], []
    unparsed = 0
    for idx, item in enumerate(items):
        if paths[idx].keys() != set(range(n)):
            raise ValueError(f"Missing samples for question {idx}")
        ordered = [paths[idx][j] for j in range(n)]
        answers = [path["answer"] for path in ordered]
        case = cases[idx]
        if answers != case["samples"][:n] or vote(ordered) != case["votes"][str(n)]:
            raise ValueError(f"Parsed answers or vote differ from archive for question {idx}")
        options = {choice[:1]: choice[2:].strip() for choice in item["options"]}
        if [choice[:2] for choice in item["options"]] != [k + ")" for k in "ABCDE"]:
            raise ValueError(f"Expected options A through E for question {idx}")
        if item["correct"] not in options or item["correct"] != case["gold"]:
            raise ValueError(f"Label mismatch for question {idx}")
        question_id = f"aqua_test_{idx:04d}"
        candidates.append({"id": question_id, "question": item["question"],
                           "options": options, "paths": ordered})
        labels.append({"id": question_id, "answer": item["correct"]})
        unparsed += answers.count(None)

    prefix = f"sc_test_n{n}"
    files = {out / f"{prefix}_candidates.jsonl": jsonl(candidates),
             out / f"{prefix}_labels.jsonl": jsonl(labels)}
    # Validate both outputs before publishing either one. Identical reruns are safe.
    out.mkdir(parents=True, exist_ok=True)
    for file, data in files.items():
        if file.exists() and file.read_bytes() != data:
            raise ValueError(f"Existing export differs: {file}")
    for file, data in files.items():
        if not file.exists():
            with file.open("xb") as dest:
                dest.write(data)
    print(json.dumps({"source_sha256": hashes, "config_sha256": checksum,
                      "questions": len(candidates), "labels": len(labels), "n": n,
                      "matched_votes": len(candidates), "unparsed_paths": unparsed,
                      "bytes": {f.name: len(data) for f, data in files.items()}}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.run, args.n, args.out)


if __name__ == "__main__":
    main()
