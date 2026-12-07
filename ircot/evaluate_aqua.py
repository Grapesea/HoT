"""Evaluate an IRCoT AQuA prediction file without starting a model server."""

import argparse
import hashlib
import json
from pathlib import Path

from metrics.aqua_choice import normalize_choice


def read_jsonl(path):
    records = []
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exception:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exception
    return records


def load_ground_truths(path):
    ground_truths = {}
    for record in read_jsonl(path):
        question_id = str(record["question_id"])
        spans = record["answers_objects"][0]["spans"]
        if len(spans) != 1:
            raise ValueError(f"Expected one gold answer for {question_id}, found {spans!r}")
        gold = str(spans[0]).strip().upper()
        if gold not in "ABCDE":
            raise ValueError(f"Expected A-E gold answer for {question_id}, found {gold!r}")
        if question_id in ground_truths:
            raise ValueError(f"Duplicate question id: {question_id}")
        ground_truths[question_id] = gold
    return ground_truths


def load_predictions(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Prediction file must be a JSON object mapping question ids to answers")
    return payload


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prediction_text(value):
    if isinstance(value, list):
        return " ".join(str(item) for item in value)
    return str(value)


def evaluate(ground_truths, predictions):
    answers = {label: 0 for label in "ABCDE"}
    confusion = {gold: {predicted: 0 for predicted in (*"ABCDE", "invalid")} for gold in "ABCDE"}
    details = []
    correct = 0
    parsed = 0

    for question_id, gold in ground_truths.items():
        raw_prediction = predictions.get(question_id, "")
        predicted = normalize_choice(prediction_text(raw_prediction))
        status = "correct" if predicted == gold else "wrong"
        if not predicted:
            status = "parse_failed" if question_id in predictions else "missing"
        if predicted:
            parsed += 1
            answers[predicted] += 1
            confusion[gold][predicted] += 1
        else:
            confusion[gold]["invalid"] += 1
        if status == "correct":
            correct += 1
        if status != "correct":
            details.append(
                {
                    "id": question_id,
                    "gold": gold,
                    "prediction": predicted or None,
                    "status": status,
                }
            )

    total = len(ground_truths)
    return {
        "n_questions": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "n_parsed": parsed,
        "parse_coverage": parsed / total if total else 0.0,
        "n_missing": sum(1 for question_id in ground_truths if question_id not in predictions),
        "n_parse_failed": sum(
            1
            for question_id in ground_truths
            if question_id in predictions and not normalize_choice(prediction_text(predictions[question_id]))
        ),
        "answer_distribution": answers,
        "confusion": confusion,
        "errors": details,
    }


def parse_args():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path, help="prediction__*.json produced by runner.py")
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=script_dir / "processed_data" / "aqua" / "test_subsampled.jsonl",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    return parser.parse_args()


def main():
    args = parse_args()
    ground_truths = load_ground_truths(args.ground_truth)
    predictions = load_predictions(args.prediction)
    report = evaluate(ground_truths, predictions)
    report["inputs"] = {
        "predictions": str(args.prediction),
        "predictions_sha256": sha256_file(args.prediction),
        "ground_truth": str(args.ground_truth),
        "ground_truth_sha256": sha256_file(args.ground_truth),
    }

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"{report['correct']}/{report['n_questions']} correct "
        f"({report['accuracy']:.2%}); parsed {report['n_parsed']}/{report['n_questions']} "
        f"({report['parse_coverage']:.2%})"
    )
    if args.output:
        print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
