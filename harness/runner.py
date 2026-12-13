"""执行器：按 policy 串起插件，处理门控、预算、回退，产出逐题轨迹。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import backends, plugins
from .contracts import HarnessResult, Path as HPath, Question, StageOutcome
from .policy import Policy, gate_ok


@dataclass
class RunContext:
    """一次运行共享的上下文：后端、插件实例、mock 标记。"""

    policy: Policy
    backend: Any = None
    plugins: dict[str, Any] = field(default_factory=dict)
    mock_components: list[str] = field(default_factory=list)

    def close(self) -> None:
        for plugin in self.plugins.values():
            closer = getattr(plugin, "close", None)
            if callable(closer):
                closer()


def build_context(policy: Policy) -> RunContext:
    ctx = RunContext(policy=policy, backend=backends.build_backend(policy.backend))
    for use, cfg in policy.sources.items():
        # 默认「配置名 = 插件类型」；需要同一个插件类型的多个实例时（比如两套 verifier
        # 产物：SC 候选一套、辩论候选一套），用 "plugin" 字段指定类型。
        plugin_type = cfg.get("plugin", use)
        ctx.plugins[use] = plugins.build(plugin_type, cfg, ctx)
        if plugin_type == "verifier" and cfg.get("kind", "mock") == "mock":
            ctx.mock_components.append(f"{use}(mock)")
        if plugin_type == "retrieval":
            ctx.mock_components.append(f"{use}(null)")
    return ctx


class _State:
    """单题的运行状态。"""

    def __init__(self, question: Question, budget: dict[str, int]):
        self.question = question
        self.budget = budget
        self.stages: list[dict[str, Any]] = []
        self.paths: dict[str, list[HPath]] = {}
        self.context: list[Any] = []
        self.answer: str | None = None
        self.source = ""
        self.metrics: dict[str, Any] = {}
        self.tokens = 0
        self.calls = 0
        self.fallbacks: list[str] = []
        self._confidence_keys: set[str] = set()
        self.cost_known = True

    def latest_paths(self) -> list[HPath]:
        for stage in reversed(list(self.paths)):
            if self.paths[stage]:
                return self.paths[stage]
        return []

    def over_budget(self) -> str | None:
        max_tokens = int(self.budget.get("max_tokens_per_question", 0) or 0)
        max_calls = int(self.budget.get("max_calls_per_question", 0) or 0)
        if max_tokens and self.tokens > max_tokens:
            return "max_tokens_per_question"
        if max_calls and self.calls > max_calls:
            return "max_calls_per_question"
        return None

    def observe(self, step, outcome: StageOutcome) -> None:
        previous = self.answer
        record = outcome.to_dict()
        record["answer_before"] = previous
        if outcome.ok and outcome.answer:
            self.answer = outcome.answer
            self.source = step.id
        # 置信度只反映「最近一个产出置信度的阶段」：先清掉上一阶段写入的键，再写入本次的。
        # 否则上一阶段的 margin 会影响本次 accept 判断。
        if outcome.confidence:
            for key in self._confidence_keys:
                self.metrics.pop(key, None)
            fresh = {key: value for key, value in outcome.confidence.items()
                     if isinstance(value, (int, float, bool))}
            self.metrics.update(fresh)
            self._confidence_keys = set(fresh)
        self.metrics["status"] = outcome.status
        self.metrics["answer_none"] = outcome.answer is None
        self.tokens += outcome.total_tokens()
        self.calls += outcome.calls
        if not outcome.cost_known:
            self.cost_known = False
        if outcome.paths:
            self.paths[step.id] = outcome.paths
        if outcome.kind == "retriever":
            self.context = list(outcome.extra.get("passages") or [])
        if not outcome.ok and previous:
            self.fallbacks.append(f"{step.id}:{outcome.status} → 保留 {self.source} 的答案")
        self.stages.append(record)


class Runner:
    def __init__(self, policy: Policy, ctx: RunContext):
        self.policy = policy
        self.ctx = ctx

    def run_question(self, question: Question) -> HarnessResult:
        started = time.perf_counter()
        state = _State(question, self.policy.budget)

        for step in self.policy.steps:
            exhausted = state.over_budget()
            if exhausted:
                state.stages.append({"stage": step.id, "use": step.use, "status": "skipped",
                                     "reason": f"budget:{exhausted}", "answer": None,
                                     "answer_before": state.answer})
                state.fallbacks.append(f"budget_exceeded:{exhausted}")
                break

            if step.when and not gate_ok(self.policy.gates.get(step.when), state.metrics):
                state.stages.append({"stage": step.id, "use": step.use, "status": "skipped",
                                     "reason": f"gate:{step.when}", "answer": None,
                                     "answer_before": state.answer})
                continue

            plugin = self.ctx.plugins[step.use]
            params = {
                **step.params,
                "stage_id": step.id,
                "paths": state.latest_paths(),
                # 按阶段 id 暴露此前所有阶段的路径，供 vote / 集成类插件跨阶段取用
                "all_paths": {sid: list(ps) for sid, ps in state.paths.items()},
                "context": state.context,
            }
            try:
                outcome = plugin.run(question, params, self.ctx)
            except Exception as exc:  # 任何插件故障都不许炸整批
                outcome = StageOutcome(stage=step.id, ok=False, status="error",
                                       errors=[f"{type(exc).__name__}: {exc}"])
            state.observe(step, outcome)

            if "accept" in self.policy.gates and gate_ok(self.policy.gates["accept"], state.metrics):
                break

        answer, source = state.answer, state.source
        if answer is None:
            for record in reversed(state.stages):
                if record.get("answer"):
                    answer = record["answer"]
                    source = f"{record['stage']}(fallback)"
                    state.fallbacks.append(f"final_fallback:{source}")
                    break

        return HarnessResult(
            id=question.id,
            answer=answer,
            source=source or "none",
            gold=question.gold,
            stages=state.stages,
            fallbacks=state.fallbacks,
            total_tokens=state.tokens,
            total_calls=state.calls,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            cost_known=state.cost_known,
        )


def run_dataset(policy: Policy, questions: list[Question], out_dir: str | Path,
                limit: int | None = None, resume: bool = True, verbose: bool = True) -> dict:
    from .eval import summarize
    from .trace import TraceWriter, build_manifest

    out_dir = Path(out_dir)
    ctx = build_context(policy)
    writer = TraceWriter(out_dir, build_manifest(policy, ctx))
    done = writer.load_done() if resume else set()
    records = writer.load_records() if resume else []
    selected = questions if limit is None else questions[:limit]
    pending = [q for q in selected if q.id not in done]

    runner = Runner(policy, ctx)
    try:
        for index, question in enumerate(pending, 1):
            record = runner.run_question(question).to_dict()
            writer.append(record)
            records.append(record)
            if verbose and (index % 25 == 0 or index == len(pending)):
                print(f"[{index}/{len(pending)}] {question.id} "
                      f"answer={record['answer']} source={record['source']}", flush=True)
    finally:
        ctx.close()

    summary = summarize(records, policy.name)
    writer.finish(summary)
    return summary
