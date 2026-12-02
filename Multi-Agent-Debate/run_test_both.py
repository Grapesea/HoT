"""Run the two preregistered token budgets sequentially on the shared AQuA test set."""
import fcntl
import hashlib
import json
from collections import Counter
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs/test_both"
URL = "http://127.0.0.1:18080/v1/chat/completions"
ROLES = ("Solve directly.", "Check units and assumptions.", "Check the options independently.")
INSTRUCTION = "Give a short justification. End with a separate line: FINAL: A (use your chosen letter)."
REVIEW = "Recheck the arguments and give your own answer. " + INSTRUCTION
EXCERPT_BYTES = 540


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def excerpt(text):
    raw = text.encode()
    if len(raw) <= EXCERPT_BYTES:
        return text
    half = EXCERPT_BYTES // 2
    return raw[:half].decode(errors="ignore") + "\n[...]\n" + raw[-half:].decode(errors="ignore")


def generate(messages, budget):
    body = dict(model="Qwen3-8B", temperature=0.0, enable_thinking=False,
                messages=messages, max_tokens=budget)
    req = Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with urlopen(req, timeout=300) as response:
                reply = json.load(response)
            break
        except (URLError, TimeoutError, ConnectionError) as exc:
            if isinstance(exc, HTTPError) and exc.code < 500 and exc.code != 429:
                raise RuntimeError(exc.read().decode()) from exc
            if attempt == 5:
                raise
            time.sleep(min(60, 5 * 2**attempt))
    text = reply["choices"][0]["message"]["content"]
    last = text.rstrip().split("\n")[-1].strip().strip("*").strip()
    match = re.fullmatch(r"FINAL:\s*([A-E])\.?", last, re.I)
    return dict(content=text, choice=match[1].upper() if match else None, usage=reply["usage"])


def majority(records):
    votes = Counter(r["choice"] for r in records)
    return next((k for k,n in votes.items() if k and n >= 2), None)


def run(items, budget):
    folder = OUT / str(budget)
    folder.mkdir(exist_ok=True)
    before = after = missing = inputs = outputs = 0
    for i, item in enumerate(items):
        path = folder / f"item_{i:04d}.json"
        question = "\n".join([item["question"], *item["options"]])
        row = json.loads(path.read_text()) if path.exists() else dict(
            row=i, question=question, gold=item["correct"], rounds=[[], []])
        for stage, records in enumerate(row["rounds"]):
            for j in range(len(records), len(ROLES)):
                msgs = [dict(role="system", content=ROLES[j] + " " + INSTRUCTION),
                        dict(role="user", content=question)]
                if stage:
                    first = row["rounds"][0]
                    peers = "\n\n".join(f"Peer {k+1}: " + excerpt(peer["content"])
                                        for k,peer in enumerate(first) if k != j)
                    msgs += [dict(role="assistant", content=excerpt(first[j]["content"])),
                             dict(role="user", content=peers + "\n\n" + REVIEW)]
                records.append(generate(msgs, budget))
                save(path, row)
        first, final = map(majority, row["rounds"])
        row.update(first_vote=first, final_vote=final)
        save(path, row)
        before += first == row["gold"]
        after += final == row["gold"]
        missing += final is None
        for group in row["rounds"]:
            for record in group:
                inputs += record["usage"]["prompt_tokens"]
                outputs += record["usage"]["completion_tokens"]
        print(f"{budget}: {i+1}/{len(items)}  first_correct={before}  final_correct={after}  no_final_majority={missing}", flush=True)
    save(folder / "summary.json", dict(total=len(items), first_vote_correct=before,
         final_vote_correct=after, final_vote_accuracy=after/len(items),
         no_final_majority=missing, prompt_tokens=inputs, completion_tokens=outputs))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = (ROOT.parent / "shared/datasets/AQuA/test.json").read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        assert digest == "de41581881ef95c5588c44ddc701c77fd480839241dd422a0d181262af24520c"
        items = [json.loads(line) for line in data.splitlines() if line.strip()]
        config = dict(dataset_sha256=digest, model="Qwen3-8B", roles=ROLES,
                      budgets=[1024,2048], temperature=0, enable_thinking=False,
                      round2_excerpt_bytes=EXCERPT_BYTES, prompt=INSTRUCTION, review=REVIEW,
                      runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        config_file = OUT / "config.json"
        if config_file.exists() and json.loads(config_file.read_text()) != json.loads(json.dumps(config)):
            raise SystemExit("Configuration changed; use a new output directory.")
        save(config_file, config)
        for budget in config["budgets"]:
            print(f"Starting {budget}", flush=True)
            run(items, budget)


if __name__ == "__main__":
    main()
