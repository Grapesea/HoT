from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
import math
import re
import time
from copy import deepcopy
from .config import resolve_config, DEFAULT_AGGREGATIONS
from .splitter import (
    DEFAULT_SPLITTER,
    VALID_SPLITTERS,
    VALID_THINK_MODES,
    sanitize_step_for_prm,
    split_steps,
    split_steps_with_meta,
)


def format_question(question):
    text = question['question']
    options = question.get('options')
    if options:
        text += '\n\nOptions:\n' + '\n'.join(f'{k}) {options[k]}' for k in sorted(options))
    return text


def aggregate(scores, method):
    if not scores or any(not math.isfinite(p) or not 0 <= p <= 1 for p in scores):
        raise ValueError('Expected nonempty scores in [0, 1]')
    if method == 'last':
        return scores[-1]
    if method == 'mean':
        return sum(scores) / len(scores)
    if method == 'min':
        return min(scores)
    if method in ('product', 'geometric_mean'):
        if 0 in scores:
            return 0.0
        log_score = sum(math.log(p) for p in scores)
        return math.exp(log_score / (len(scores) if method == 'geometric_mean' else 1))
    raise ValueError(f'Unknown aggregation: {method}')


@dataclass
class VerificationResult:
    path_id: str
    outcome_score: float | None = None
    step_scores: list[float] | None = None
    steps: list[str] | None = None
    verification_cot: list[str] | None = None
    path_score: float | None = None
    step_labels: list | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str | None = None
    truncated: bool | None = None
    status: str = 'ok'
    failure_reason: str | None = None


class ThinkPRMAdapter:
    """Wrap an existing official prm.ThinkPRM instance, without downloading anything."""
    display_name = 'ThinkPRM'
    requires_steps = True
    default_splitter = DEFAULT_SPLITTER
    score_level = 'path'

    def __init__(self, official_model=None, *, config=None):
        self.model = official_model
        self.config = deepcopy(config or {})
        self.owns_model = official_model is None

    def load(self):
        if self.model is None:
            from .runtime import load_official
            self.model = load_official(self.config)
        return self

    def unload(self):
        if self.owns_model:
            self.model = None
            from .runtime import release_references
            release_references()

    def score(self, question, path):
        return self.score_batch(question, [path])[0]

    def score_batch(self, question, paths):
        if not paths:
            return []
        self.load()
        cleaned_steps = [
            [s for s in (sanitize_step_for_prm(step) for step in p['steps']) if s] or p['steps']
            for p in paths
        ]
        outputs = self.model.predict_correctness_batch(
            [format_question(question)] * len(paths), cleaned_steps)
        if len(outputs) != len(paths):
            raise ValueError('ThinkPRM result count differs from candidate count')
        results = []
        for path, steps_used, output in zip(paths, cleaned_steps, outputs):
            raw_score = output.get('prefix_score')
            try:
                score = float(raw_score)
            except (TypeError, ValueError, OverflowError):
                score = None
            valid = score is not None and math.isfinite(score) and 0 <= score <= 1
            results.append(VerificationResult(
                path_id=path['path_id'], path_score=score if valid else None,
                steps=steps_used, verification_cot=output.get('outputs'),
                step_labels=output.get('step_labels'),
                prompt_tokens=output.get('prompt_tokens'),
                completion_tokens=output.get('completion_tokens'),
                total_tokens=output.get('total_tokens'),
                finish_reason=output.get('finish_reason'),
                truncated=output.get('truncated'),
                status='ok' if valid else 'invalid_score',
                failure_reason=None if valid else f'ThinkPRM returned an invalid prefix_score: {raw_score!r}'))
        return results


class Verifier:
    """Config is a plain dict; adapter implements score_batch(question, prepared_paths)."""
    def __init__(self, config=None, *, adapter=None):
        self.config = resolve_config(config)
        self.adapter = adapter if adapter is not None else ThinkPRMAdapter(config=self.config)
        self.model = self.config['verifier']['model']
        self.method = self.config['selection']['method']
        if self.method not in ('weighted_voting', 'best_of_n'):
            raise ValueError('Unknown selection method')
        self.requires_steps = getattr(self.adapter, 'requires_steps', True)
        self.score_level = getattr(self.adapter, 'score_level', 'path')
        if self.score_level not in ('path', 'step'):
            raise ValueError('Adapter score_level must be path or step')
        scoring = self.config['scoring']
        self.splitter = (scoring.get('splitter', getattr(self.adapter, 'default_splitter', DEFAULT_SPLITTER))
                         if self.requires_steps else None)
        if self.requires_steps and self.splitter not in VALID_SPLITTERS:
            raise ValueError(f'Unknown splitter: {self.splitter}')
        self.think_mode = scoring.get('think_mode', 'auto') if self.requires_steps else None
        if self.requires_steps and self.think_mode not in VALID_THINK_MODES:
            raise ValueError(f'Unknown think_mode: {self.think_mode}')
        self.aggregation = scoring.get('aggregation')
        if self.score_level == 'path' and self.aggregation is not None:
            name = getattr(self.adapter, 'display_name', type(self.adapter).__name__)
            raise ValueError(f'{name} 只支持路径级评分，不支持步骤分数聚合。')
        if self.score_level == 'step':
            self.aggregation = self.aggregation or DEFAULT_AGGREGATIONS[self.method]
            if self.aggregation not in ('last', 'mean', 'min', 'product', 'geometric_mean'):
                raise ValueError(f'Unknown aggregation: {self.aggregation}')
        # Store effective settings; ignored splitters must not affect caching.
        scoring.clear()
        if self.requires_steps:
            scoring['splitter'] = self.splitter
            if self.think_mode != 'auto':
                scoring['think_mode'] = self.think_mode
        if self.aggregation is not None:
            scoring['aggregation'] = self.aggregation
        cache = self.config.get('cache_path')
        self.cache_path = Path(cache) if cache else None
        self.cache = {}
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                record = json.loads(line)
                self.cache[record['key']] = record

    def load(self):
        if hasattr(self.adapter, 'load'):
            self.adapter.load()
        return self

    def unload(self):
        if hasattr(self.adapter, 'unload'):
            self.adapter.unload()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.unload()

    def verify(self, question, paths):
        if len({p['path_id'] for p in paths}) != len(paths):
            raise ValueError('path_id must be unique within a question')
        prepared = [dict(p, steps=split_steps(p['reasoning'], self.splitter, think_mode=self.think_mode)
                         if self.requires_steps else None) for p in paths]
        # Selection and aggregation do not affect raw model outputs.
        identity = {k: v for k, v in self.config.items() if k not in ('selection', 'scoring', 'cache_path')}
        # Deployment memory budgets do not change raw scoring identity.
        identity['runtime'] = {k: v for k, v in identity['runtime'].items()
                               if k != 'gpu_memory_gb'}
        identity.update(question=question, paths=prepared, model=self.model,
                        splitter=self.splitter, score_level=self.score_level, version=1)
        if self.requires_steps and self.think_mode != 'auto':
            identity['think_mode'] = self.think_mode
        key = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        cached = key in self.cache
        started = time.perf_counter()
        if not paths:
            raw = []
        elif cached:
            raw = self.cache[key]['results']
        else:
            if self.adapter is None:
                raise RuntimeError('Inject ThinkPRMAdapter(official_model) or another scoring adapter')
            has_content = ((lambda p: bool(p['steps'])) if self.requires_steps
                           else (lambda p: bool(p['reasoning'].strip())))
            scoreable = [p for p in prepared if has_content(p)]
            scored = self.adapter.score_batch(question, scoreable) if scoreable else []
            if [r.path_id for r in scored] != [p['path_id'] for p in scoreable]:
                raise ValueError('Adapter must preserve path IDs and input order')
            scored = iter(scored)
            raw = [asdict(next(scored)) if has_content(p) else asdict(VerificationResult(
                path_id=p['path_id'], steps=[], status='empty_reasoning',
                failure_reason='Reasoning is empty after step splitting')) for p in prepared]
            record = {'key': key, 'results': raw, 'identity': identity, 'scoring_seconds': time.perf_counter() - started}
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self.cache_path.open('a') as f:
                    f.write(json.dumps(record, ensure_ascii=False) + '\n')
            self.cache[key] = record
        rows = []
        for path, result in zip(paths, raw):
            row = dict(result, answer=path.get('answer'))
            if row['status'] != 'ok':
                row['path_score'] = None
                rows.append(row)
                continue
            score = row['path_score'] if self.aggregation is None else aggregate(row['step_scores'], self.aggregation)
            if score is None or not math.isfinite(score) or not 0 <= score <= 1:
                row.update(path_score=None, status='invalid_score',
                           failure_reason=f'Expected a finite path score in [0, 1], got {score!r}')
            else:
                row['path_score'] = score
            rows.append(row)
        selected = select_answer(rows, self.method)
        scored_rows = [r for r in rows if r['status'] != 'empty_reasoning']
        if not scored_rows:
            token_usage = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0,
                               n_scored_paths=0, n_truncated_paths=0)
        elif all(r.get('total_tokens') is not None for r in scored_rows):
            token_usage = dict(
                prompt_tokens=sum(r['prompt_tokens'] for r in scored_rows),
                completion_tokens=sum(r['completion_tokens'] for r in scored_rows),
                total_tokens=sum(r['total_tokens'] for r in scored_rows),
                n_scored_paths=len(scored_rows),
                n_truncated_paths=sum(1 for r in scored_rows if r.get('truncated') is True),
            )
        else:
            token_usage = None
        return dict(model=self.model, selection_method=self.method,
                    aggregation_method=self.aggregation, path_scores=rows,
                    cache_hit=cached, elapsed_seconds=time.perf_counter() - started,
                    scoring_seconds=self.cache.get(key, {}).get('scoring_seconds', 0.0),
                    token_usage=token_usage,
                    **selected)


def select_answer(rows, method='weighted_voting'):
    if method not in ('weighted_voting', 'best_of_n'):
        raise ValueError('Unknown selection method')
    valid = [r for r in rows if r['answer'] is not None and r['path_score'] is not None and r['status'] == 'ok']
    weights = {}
    for row in valid:
        a = row['answer']
        weights[a] = weights.get(a, 0.0) + row['path_score']
    ranked = sorted(weights, key=lambda a: -weights[a])  # ties retain first appearance
    total = sum(weights.values())
    best = max(valid, key=lambda r: r['path_score']) if valid else None
    answer = (ranked[0] if method == 'weighted_voting' else best['answer']) if valid else None
    share = weights[ranked[0]] / total if total else 0.0
    margin = ((weights[ranked[0]] - weights[ranked[1]]) / total if len(ranked) > 1 else 1.0) if total else 0.0
    max_score = best['path_score'] if best else 0.0
    if method == 'best_of_n':
        best_scores = {}
        for row in valid:
            a = row['answer']
            best_scores[a] = max(best_scores.get(a, row['path_score']), row['path_score'])
        runner_up = max((score for a, score in best_scores.items() if a != answer), default=0.0)
        margin = max_score - runner_up if max_score > 0 else 0.0
    return dict(answer=answer, confidence=dict(
        top1_share=share if method == 'weighted_voting' else max_score,
        margin=margin, max_path_score=max_score), answer_scores=weights,
        status=('no_valid_path' if not valid else 'ok' if total else 'no_positive_score'))
