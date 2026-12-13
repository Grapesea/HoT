"""投票/集成插件：把多个阶段的产出合并后统一计票。

两种模式，对应两种问题：

- ``mode="path"``（默认）：把各阶段的**所有路径**汇到一起算总票数。
  适合「同源多路径」，比如 SC@10 的 10 条采样。
- ``mode="source"``：每个阶段先各自算出多数答案，**每个阶段只投一票**（可加权）。
  适合「异质来源」，比如 SC、IRCoT、辩论各出 1 个答案——这样不会被路径数多的那一方压倒。

配置示例：

```json
"vote": {"from": ["sc40", "ircot", "debate"], "mode": "source",
         "weights": {"sc40": 10, "ircot": 2, "debate": 1}}
```

合并后的 path_id 会加上阶段前缀，避免不同阶段撞名；
``mode="source"`` 时保留一条合成路径，``meta.origin_stage`` 记录它来自谁。
"""
from __future__ import annotations

from typing import Any

from ..contracts import Path, Question, StageOutcome, vote


class VotePlugin:
    name = "vote"
    kind = "aggregator"

    def __init__(self, cfg: dict, ctx=None):
        self.from_stages = list(cfg.get("from") or [])
        self.weights = dict(cfg.get("weights") or {})
        self.mode = cfg.get("mode", "path")
        # 平票处理：abstain（默认，返回 None，由 Runner 保留上一阶段答案）
        #          first（取 from 里第一个来源的答案）
        #          某个阶段 id（取该阶段自己的多数答案）
        self.ties = cfg.get("ties", "abstain")
        if self.mode not in ("path", "source"):
            raise ValueError(f"vote.mode 只能是 path 或 source，收到 {self.mode!r}")

    def _weight(self, stage: str) -> int:
        try:
            return max(1, int(self.weights.get(stage, 1)))
        except (TypeError, ValueError):
            return 1

    def run(self, question: Question, params: dict[str, Any], ctx) -> StageOutcome:
        stage_id = params.get("stage_id", "vote")
        all_paths: dict[str, list[Path]] = params.get("all_paths") or {}
        sources = params.get("from") or self.from_stages
        mode = params.get("mode", self.mode)
        if not sources:
            return StageOutcome(stage=stage_id, kind="aggregator", ok=False,
                                status="error", errors=["vote 需要 from 参数"])

        merged: list[Path] = []
        missing: list[str] = []
        per_stage: dict[str, int] = {}
        for source in sources:
            paths = all_paths.get(source) or []
            per_stage[source] = len(paths)
            if not paths:
                missing.append(source)
                continue

            weight = self._weight(source)
            if mode == "source":
                # 每个阶段先内部投票，再把它的多数答案当作一票
                local = vote(paths)
                if local["answer"] is None:
                    continue
                for index in range(weight):
                    merged.append(Path(
                        path_id=f"{source}:majority#{index}",
                        reasoning="",
                        answer=local["answer"],
                        prompt_id=paths[0].prompt_id,
                        stage=stage_id,
                        meta={"origin_stage": source, "local_top1_share": local["top1_share"]},
                    ))
            else:
                for index in range(weight):
                    for path in paths:
                        merged.append(Path(
                            path_id=f"{source}:{path.path_id}" + (f"#{index}" if weight > 1 else ""),
                            reasoning=path.reasoning,
                            answer=path.answer,
                            prompt_id=path.prompt_id,
                            stage=stage_id,
                            meta={"origin_stage": source,
                                  "path_score": path.meta.get("path_score")},
                        ))

        if not merged:
            return StageOutcome(stage=stage_id, kind="aggregator", ok=False,
                                status="no_valid_path", errors=[f"没有可用答案：{missing}"])

        stats = vote(merged)
        answer = stats["answer"]
        tie_break = None
        if answer is None and stats["tie"]:
            tie_break = params.get("ties", self.ties)
            answer = self._break_tie(tie_break, sources, all_paths)

        return StageOutcome(
            stage=stage_id, kind="aggregator", ok=True, status="ok",
            paths=merged, answer=answer, confidence=stats,
            tokens={}, calls=0, cost_known=False,
            extra={"from": sources, "mode": mode, "weights": self.weights,
                   "ties": params.get("ties", self.ties), "tie_break_used": tie_break,
                   "per_stage": per_stage, "missing_stages": missing},
        )

    def _break_tie(self, rule, sources: list[str], all_paths: dict[str, list[Path]]):
        """平票时按配置取一个答案；取不到就返回 None（上层保留上一阶段答案）。"""
        if not rule or rule == "abstain":
            return None
        target = sources[0] if rule == "first" else rule
        local = vote(all_paths.get(target) or [])
        return local["answer"]