"""Compare greedy CoT with self-consistency on an AQuA JSON-lines split."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed


def parse_answer(text):
    lines = text.strip().splitlines()
    if lines:
        last_line = lines[-1].replace("**", "").strip()
        match = re.fullmatch(
            r"Final answer:\s*\(?([A-E])\)?[.!]?", last_line, re.IGNORECASE
        )
        if match:
            return match.group(1).upper()
    return None


def vote(paths):
    counts = Counter(p["answer"] for p in paths if p["answer"] is not None)
    winners = [key for key, count in counts.items() if count == max(counts.values())]
    return {
        "counts": dict(counts),
        "answer": winners[0] if len(winners) == 1 else None,
        "tie": len(winners) > 1,
    }


def generate_paths(model, tokenizer, inputs, count, max_tokens, sample):
    options = {"temperature": 0.7, "top_p": 0.95, "top_k": 0} if sample else {}
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=sample,
            num_return_sequences=count,
            max_new_tokens=max_tokens,
            pad_token_id=tokenizer.eos_token_id,
            **options,
        )
    end_ids = model.generation_config.eos_token_id
    end_ids = {end_ids} if isinstance(end_ids, int) else set(end_ids or [])
    paths = []
    for row in output[:, inputs["input_ids"].shape[1]:].tolist():
        length = next((i + 1 for i, token in enumerate(row) if token in end_ids), len(row))
        text = tokenizer.decode(row[:length], skip_special_tokens=True)
        paths.append({"text": text, "answer": parse_answer(text), "tokens": length})
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    qwen_cache = Path.home() / ".cache/modelscope/hub/models/qwen/Qwen3-8B"
    parser.add_argument(
        "--model",
        default=str(qwen_cache) if (qwen_cache / "config.json").is_file() else "Qwen/Qwen3-8B",
        help="Local model path or cached Hugging Face ID (default: Qwen/Qwen3-8B)",
    )
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New JSONL output file")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.limit, args.samples, args.max_tokens) < 1:
        parser.error("--limit, --samples and --max-tokens must be positive")
    data = args.data.read_bytes()
    items = [json.loads(line) for line in data.splitlines() if line.strip()][:args.limit]
    if not items:
        parser.error("empty dataset")
    if args.output.exists():
        parser.error("output already exists, choose a new file")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True
    ).to("cuda").eval()
    template_options = {"enable_thinking": False} if model.config.model_type == "qwen3" else {}
    metadata = {
        "model": args.model, "data_sha256": hashlib.sha256(data).hexdigest(),
        "model_type": model.config.model_type, "chat_template_options": template_options,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "seed": args.seed, "samples": args.samples, "max_tokens": args.max_tokens,
        "temperature": 0.7, "top_p": 0.95, "top_k": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for i, item in enumerate(items):
            prompt = (
                item["question"] + "\n" + "\n".join(item["options"]) +
                "\nSolve the problem step by step. End with a separate line in the "
                "format 'Final answer: X', replacing X with one letter from A to E."
            )
            inputs = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True,
                tokenize=True, return_dict=True, return_tensors="pt", **template_options,
            ).to(model.device)
            set_seed(args.seed + i)
            greedy = generate_paths(model, tokenizer, inputs, 1, args.max_tokens, False)[0]
            samples = generate_paths(model, tokenizer, inputs, args.samples, args.max_tokens, True)
            result = vote(samples)
            row = {
                "index": i, "prompt": prompt, "gold": item["correct"], "greedy": greedy,
                "samples": samples, "vote": result, "config": metadata,
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(i, "gold", item["correct"], "greedy", greedy["answer"], "vote", result, flush=True)


if __name__ == "__main__":
    main()
