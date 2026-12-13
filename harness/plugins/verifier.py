"""Verifier 插件：把 Verifier 模块的路径评分接入编排。

三种使用姿态：

- ``kind="library"``：真机。``sys.path`` 注入 ``verifier/``，构造 ``verifier.Verifier``，
  模型在第一次缓存未命中时才加载，跑完可以 ``unload()`` 释放显存。
- ``kind="mock"``：确定性伪评分。**只用于打通管线与单测，绝不能写进报告**；
  产出会在 summary 里标记 ``mock_components``。
- 无论哪种，都遵守 Verifier 作者定下的失败语义：
  ``status="no_valid_path"`` 不当作答案，回退到上一阶段的答案并记录 ``fallbacks``。
"""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
import time
from typing import Any

from .. import layout
from ..contracts import Path, Question, StageOutcome


def _load_verifier_class():
    root = str(layout.resolve("verifier"))
    if root not in sys.path:
        sys.path.insert(0, root)
    module = importlib.import_module("verifier")
    if not hasattr(module, "Verifier"):  # 说明吃到的是同名命名空间目录
        raise ImportError("导入到的是 verifier 命名空间目录，而非 verifier/verifier 包")
    return module.Verifier


class MockScorer:
    """确定性伪评分：同样的题与路径永远得到同样的分数。

    刻意保留一条真实语义：**推理原文为空时不给分**。回放的 SC 存档只有答案、
    没有原文（``paths_gpu*.jsonl`` 未入库），因此会稳定触发 ``no_valid_path``，
    正好用来验证 harness 的回退逻辑。
    """

    name = "mock"

    def __init__(self, seed: str = "mock-v1"):
        self.seed = seed

    def score(self, question: Question, paths: list[Path]) -> StageOutcome:
        scores: dict[str, float | None] = {}
        for path in paths:
            if not path.reasoning.strip():
                scores[path.path_id] = None
                continue
            digest = hashlib.sha256(
                f"{self.seed}\0{question.id}\0{path.path_id}\0{path.reasoning[:400]}".encode()
            ).digest()
            scores[path.path_id] = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
        for path in paths:
            path.meta["path_score"] = scores[path.path_id]
        valid = [(p, scores[p.path_id]) for p in paths if scores[p.path_id] is not None]
        if not valid:
            return StageOutcome(stage="verify", kind="scorer", ok=False,
                                status="no_valid_path", paths=paths, answer=None,
                                confidence={"top1_share": 0.0, "margin": 0.0,
                                            "max_path_score": 0.0},
                                errors=["所有路径都缺推理原文，无法评分"],
                                extra={"mock": True, "path_scores": scores},
                                cost_known=False)
        weights: dict[str, float] = {}
        for path, score in valid:
            if path.answer:
                weights[path.answer] = weights.get(path.answer, 0.0) + float(score)
        if not weights:
            return StageOutcome(stage="verify", kind="scorer", ok=False,
                                status="no_valid_path", paths=paths, answer=None,
                                confidence={"top1_share": 0.0, "margin": 0.0,
                                            "max_path_score": 0.0},
                                extra={"mock": True, "path_scores": scores},
                                cost_known=False)
        ranked = sorted(weights, key=lambda a: -weights[a])
        total = sum(weights.values())
        best = max(valid, key=lambda item: item[1])
        margin = ((weights[ranked[0]] - weights[ranked[1]]) / total) if len(ranked) > 1 else 1.0
        return StageOutcome(
            stage="verify", kind="scorer", ok=True, status="ok", paths=paths,
            answer=ranked[0],
            confidence={
                "top1_share": weights[ranked[0]] / total if total else 0.0,
                "margin": margin,
                "max_path_score": float(best[1]),
                "answer_scores": weights,
            },
            calls=0, cost_known=False,
            extra={"mock": True, "path_scores": scores, "selection_method": "weighted_voting"},
        )


class LibraryScorer:
    name = "verifier"

    def __init__(self, cfg: dict, adapter=None):
        Verifier = _load_verifier_class()
        self.config = cfg
        # ``adapter`` 只用于测试注入（真实使用时为 None，由 Verifier 自己懒加载 ThinkPRM）
        self.verifier = Verifier(cfg.get("config") or {}, adapter=adapter)

    def score(self, question: Question, paths: list[Path]) -> StageOutcome:
        started = time.perf_counter()
        result = self.verifier.verify(
            question.to_verifier(),
            [path.to_verifier() for path in paths],
        )
        for row in result.get("path_scores") or []:
            for path in paths:
                if path.path_id == row.get("path_id"):
                    path.meta["path_score"] = row.get("path_score")
        usage = result.get("token_usage") or {}
        status = result.get("status", "ok")
        confidence = dict(result.get("confidence") or {})
        if result.get("answer_scores"):
            confidence["answer_scores"] = result["answer_scores"]
        return StageOutcome(
            stage="verify", kind="scorer", ok=(status == "ok"),
            status=status, paths=paths, answer=result.get("answer"),
            confidence=confidence,
            tokens={"prompt": usage.get("prompt_tokens") or 0,
                    "completion": usage.get("completion_tokens") or 0,
                    "total": usage.get("total_tokens") or 0},
            calls=usage.get("n_scored_paths") or 0,
            latency_ms=int((time.perf_counter() - started) * 1000),
            extra={"mock": False, "selection_method": result.get("selection_method"),
                   "aggregation": result.get("aggregation_method"),
                   "cache_hit": result.get("cache_hit"),
                   "path_scores": {row["path_id"]: row.get("path_score")
                                   for row in result.get("path_scores") or []}},
        )


class PredictionsScorer:
    """回放一次**真实**评分产物（``python -m verifier verify --output predictions.jsonl``）。

    这是让 P2/P3 在没有 GPU 的机器上产出真实准确率的关键：
    分数是 ThinkPRM 真正算出来的，harness 只负责按 id 贴回候选路径，再复用 verifier 的选择语义。
    """

    name = "predictions"

    def __init__(self, path: str):
        self.path = layout.resolve(path)
        if not self.path.is_file():
            raise FileNotFoundError(
                f"找不到评分产物：{self.path}（先按任务卡 B 在 GPU 机器上跑一次）")
        self.items: dict[str, dict] = {}
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("id") is not None:
                self.items[str(row["id"])] = row
        self.fingerprint = layout.sha256_file(self.path)

    def score(self, question: Question, paths: list[Path]) -> StageOutcome:
        row = self.items.get(question.id)
        if row is None:
            return StageOutcome(stage="verify", kind="scorer", ok=False,
                                status="no_valid_path",
                                errors=[f"评分产物里没有 {question.id}"])
        result = row.get("result") or {}
        rows = result.get("path_scores") or []
        by_id = {str(item.get("path_id")): item for item in rows}
        matched = 0
        for path in paths:
            item = by_id.get(path.path_id)
            if item is not None:
                path.meta["path_score"] = item.get("path_score")
                matched += 1
        matched_by = "path_id"
        if matched == 0 and len(rows) == len(paths):
            # 候选导出与辩论存档的 path_id 命名可能不同（debate_r2_role1 vs debate_2048_r2_role1），
            # 数量一致时按顺序对齐，避免分数贴不回去。
            for path, item in zip(paths, rows):
                path.meta["path_score"] = item.get("path_score")
            matched = len(paths)
            matched_by = "order"
        usage = result.get("token_usage") or {}
        tokens: dict[str, int] = {}
        if usage:
            tokens = {
                "prompt": int(usage.get("prompt_tokens") or 0),
                "completion": int(usage.get("completion_tokens") or 0),
                "total": int(usage.get("total_tokens") or 0),
            }
        status = str(result.get("status") or "ok")
        return StageOutcome(
            stage="verify", kind="scorer", ok=(status == "ok"), status=status,
            paths=paths, answer=result.get("answer"),
            confidence=dict(result.get("confidence") or {}),
            tokens=tokens, calls=int(usage.get("n_scored_paths") or 0),
            cost_known=bool(tokens.get("total")),
            extra={"source": "predictions", "matched_paths": matched,
                   "matched_by": matched_by,
                   "selection_method": result.get("selection_method"),
                   "aggregation": result.get("aggregation_method"),
                   "path_scores": {key: item.get("path_score")
                                   for key, item in by_id.items()}},
        )


class VerifierPlugin:
    name = "verifier"
    kind = "scorer"

    def __init__(self, cfg: dict, ctx):
        self.cfg = cfg
        kind = cfg.get("kind", "mock")
        if kind == "mock":
            self.impl = MockScorer(cfg.get("seed", "mock-v1"))
        elif kind == "predictions":
            self.impl = PredictionsScorer(cfg["path"])
        elif kind == "library":
            self.impl = LibraryScorer(cfg, adapter=cfg.get("_adapter"))
        else:
            raise ValueError(f"未知 verifier.kind：{kind}")
        self.is_mock = kind == "mock"

    def run(self, question: Question, params: dict[str, Any], ctx) -> StageOutcome:
        paths = params.get("paths") or []
        if not paths:
            return StageOutcome(stage=params.get("stage_id", "verify"), kind="scorer",
                                ok=False, status="no_valid_path",
                                errors=["没有可评分的候选路径"])
        outcome = self.impl.score(question, paths)
        outcome.stage = params.get("stage_id", "verify")
        return outcome

    def close(self) -> None:
        if hasattr(self.impl, "verifier"):
            try:
                self.impl.verifier.unload()
            except Exception:  # 释放失败不应影响结果
                pass
