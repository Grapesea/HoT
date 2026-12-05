"""Convert AQuA JSONL files into IRCoT's standard processed-data format."""

import argparse
import json
import re
from pathlib import Path


DATASET_NAME = "aqua"
OPTION_LABELS = "ABCDE"
EXPECTED_OPTION_COUNT = len(OPTION_LABELS)


def format_options(options):
    if len(options) != EXPECTED_OPTION_COUNT:
        raise ValueError(f"Expected {EXPECTED_OPTION_COUNT} AQuA options, found {len(options)}")

    formatted = []
    for label, option in zip(OPTION_LABELS, options):
        option = str(option).strip()
        option = re.sub(rf"^\s*\(?{label}\)?[.)]\s*", "", option, count=1, flags=re.IGNORECASE)
        if not option:
            raise ValueError(f"Empty AQuA option {label}")
        formatted.append(f"({label.lower()}) {option}")
    return " ".join(formatted)


def convert_instance(raw_instance, split, index):
    question = str(raw_instance["question"]).strip()
    if not question:
        raise ValueError("AQuA question cannot be empty")

    correct = str(raw_instance["correct"]).strip().upper()
    if correct not in OPTION_LABELS:
        raise ValueError(f"Expected AQuA answer in A-E, found {correct!r}")

    options = format_options(raw_instance["options"])
    question_id = str(raw_instance.get("id") or f"{DATASET_NAME}-{split}-{index:06d}")
    answers_object = {
        "number": "",
        "date": {"day": "", "month": "", "year": ""},
        "spans": [correct],
    }

    return {
        "dataset": DATASET_NAME,
        "question_id": question_id,
        "question_text": f"{question}\nAnswer Choices: {options}",
        "answers_objects": [answers_object],
        "contexts": [],
        "options": raw_instance["options"],
        "rationale": raw_instance.get("rationale", ""),
        "split": split,
    }


def convert_file(input_path, output_path, split):
    with input_path.open("r", encoding="utf-8") as input_file:
        raw_instances = [json.loads(line) for line in input_file if line.strip()]

    converted = [convert_instance(instance, split, index) for index, instance in enumerate(raw_instances)]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        for instance in converted:
            output_file.write(json.dumps(instance, ensure_ascii=False) + "\n")
    return len(converted)


def parse_args():
    repo_root = Path(__file__).resolve().parents[2]
    ircot_root = repo_root / "ircot"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=repo_root / "self-consistency" / "data",
        help="Directory containing aqua-{split}-26b64ed.json files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ircot_root / "processed_data" / DATASET_NAME,
        help="IRCoT processed_data/aqua output directory.",
    )
    parser.add_argument("--splits", nargs="+", choices=("dev", "test"), default=("dev", "test"))
    return parser.parse_args()


def main():
    args = parse_args()
    for split in args.splits:
        input_path = args.source_dir / f"aqua-{split}-26b64ed.json"
        if not input_path.exists():
            raise FileNotFoundError(f"Missing AQuA source file: {input_path}")

        full_output_path = args.output_dir / f"{split}.jsonl"
        sampled_output_path = args.output_dir / f"{split}_subsampled.jsonl"
        count = convert_file(input_path, full_output_path, split)
        convert_file(input_path, sampled_output_path, split)
        print(f"Wrote {count} AQuA {split} examples to {full_output_path} and {sampled_output_path.name}")


if __name__ == "__main__":
    main()
