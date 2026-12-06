"""JSONL batch verification and offline comparison: python -m verifier --help."""
import argparse
from collections import Counter
import json
from pathlib import Path
from .core import Verifier, select_answer


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def read_config(path):
    text = Path(path).read_text(encoding='utf-8')
    if Path(path).suffix.lower() in ('.yaml', '.yml'):
        try:
            import yaml
        except ImportError as exc:
            raise ImportError('YAML requires PyYAML; JSON config has no extra dependencies') from exc
        return yaml.safe_load(text)
    return json.loads(text)


def run(config, input_path, output_path):
    if Path(input_path).resolve() == Path(output_path).resolve():
        raise ValueError('Input and output must be different files')
    # Exclusive creation avoids silently replacing previous experiments.
    with Path(output_path).open('x', encoding='utf-8') as output, Verifier(config) as verifier:
        for item in read_jsonl(input_path):
            q = item['question'] if isinstance(item.get('question'), dict) else item
            # Forward only inference inputs, never evaluation labels/rationales.
            question = {k: q[k] for k in ('id', 'question', 'options') if k in q}
            paths = [{k: p[k] for k in ('path_id', 'prompt_id', 'reasoning', 'answer') if k in p}
                     for p in item['paths']]
            result = verifier.verify(question, paths)
            output.write(json.dumps({'id': question['id'], 'result': result}, ensure_ascii=False) + '\n')
            output.flush()


def evaluate(predictions_path, labels_path):
    """Exact match on upstream-normalized answers; gold data never reaches Verifier."""
    gold = {}
    for item in read_jsonl(labels_path):
        if item['id'] in gold or item['answer'] is None:
            raise ValueError('Labels require unique IDs and non-null answers')
        gold[item['id']] = item['answer']
    correct = dict(majority_voting=0, weighted_voting=0, best_of_n=0)
    covered = 0
    details = []
    seen = set()
    scored_paths = 0
    truncated_paths = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    has_token_stats = True
    has_truncation_stats = True
    for item in read_jsonl(predictions_path):
        qid = item['id']
        if qid in seen or qid not in gold:
            raise ValueError('Prediction IDs must be unique and present in labels')
        seen.add(qid)
        rows = item['result']['path_scores']
        for row in rows:
            if row.get('status') == 'empty_reasoning':
                continue
            scored_paths += 1
            if row.get('total_tokens') is None:
                has_token_stats = False
            else:
                prompt_tokens += row['prompt_tokens']
                completion_tokens += row['completion_tokens']
                total_tokens += row['total_tokens']
            if row.get('truncated') is None:
                has_truncation_stats = False
            elif row['truncated']:
                truncated_paths += 1
        votes = Counter(row['answer'] for row in rows if row['answer'] is not None)
        majority = max(votes, key=votes.get) if votes else None
        answers = {'majority_voting': majority}
        for method in ('weighted_voting', 'best_of_n'):
            answers[method] = select_answer(rows, method)['answer']
        for method, answer in answers.items():
            correct[method] += answer == gold[qid]
        covered += gold[qid] in votes
        details.append(dict(id=qid, gold=gold[qid], answers=answers))
    if not seen:
        raise ValueError('No predictions to evaluate')
    if seen != set(gold):
        raise ValueError('Labels and predictions must cover the same question IDs')
    token_usage = (dict(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        mean_tokens_per_question=total_tokens / len(seen),
        n_scored_paths=scored_paths,
        n_truncated_paths=truncated_paths if has_truncation_stats else None,
        truncation_rate=((truncated_paths / scored_paths) if scored_paths else 0.0)
                        if has_truncation_stats else None,
    ) if has_token_stats else None)
    return dict(n_questions=len(seen), accuracy={k: v / len(seen) for k, v in correct.items()},
                candidate_coverage=covered / len(seen), token_usage=token_usage, details=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    verify = commands.add_parser('verify', help='Score candidates using local ThinkPRM weights or cached scores')
    verify.add_argument('--config', required=True)
    verify.add_argument('--input', required=True)
    verify.add_argument('--output', required=True)
    comparison = commands.add_parser('evaluate', help='Compare selection strategies without loading a model')
    comparison.add_argument('--predictions', required=True)
    comparison.add_argument('--labels', required=True)
    comparison.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'verify':
        run(read_config(args.config), args.input, args.output)
    else:
        report = evaluate(args.predictions, args.labels)
        with Path(args.output).open('x', encoding='utf-8') as output:
            json.dump(report, output, ensure_ascii=False, indent=2)
            output.write('\n')


if __name__ == '__main__':
    main()
