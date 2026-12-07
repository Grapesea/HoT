"""接线测试：证明 harness 真的插在 verifier 模块上，而不只是"长得像"。

不加载任何权重：用的是 verifier 模块自己的 ``Verifier(config, adapter=...)`` 注入点，
以及它公开的 ``VerificationResult``。三种场景：

1. 正常评分 → harness 的 StageOutcome 字段映射正确（答案、margin、path_scores）；
2. 全部分数非法 → 转成 ``no_valid_path``，由上层回退；
3. 没有 adapter（等价于没有 GPU/权重）→ 抛异常，Runner 降级而不是崩掉。
"""
from __future__ import annotations

import sys
import unittest

from harness import datasets
from harness.contracts import Path
from harness.plugins.verifier import VerifierPlugin, _load_verifier_class
from harness.policy import Policy, Step
from harness.runner import Runner, build_context

CONFIG = {
    # cache_path 设为 None，测试不往 verifier/cache/ 写东西
    "verifier": {"model": "launch/ThinkPRM-1.5B"},
    "runtime": {"gpu_memory_gb": 6.0},
    "scoring": {"splitter": "structured"},
    "selection": {"method": "weighted_voting"},
    "cache_path": None,
}
REASONING = "Step 1: compute total.\nStep 2: divide by count.\nThe answer is D."


def _result_class():
    _load_verifier_class()  # 确保 sys.modules["verifier"] 就绪
    return sys.modules["verifier"].VerificationResult


class FixedAdapter:
    """按「答案字母」给固定分数的假适配器。"""

    requires_steps = True
    score_level = "path"
    default_splitter = "structured"
    display_name = "FixedAdapter"

    def __init__(self, mapping: dict[str, float | None]):
        self.mapping = mapping
        self.calls = 0

    def score_batch(self, question, paths):
        Result = _result_class()
        self.calls += 1
        output = []
        for path in paths:
            score = self.mapping.get(path.get("answer"))
            output.append(Result(
                path_id=path["path_id"],
                path_score=score,
                steps=path.get("steps"),
                prompt_tokens=1, completion_tokens=1, total_tokens=2,
                finish_reason="stop", truncated=False,
                status="ok" if score is not None else "invalid_score",
                failure_reason=None if score is not None else "fixed: no score",
            ))
        return output


def _paths(answers: list[str]) -> list[Path]:
    return [Path(path_id=f"p{i}", reasoning=REASONING, answer=a, prompt_id="test")
            for i, a in enumerate(answers)]


def _plugin(mapping) -> VerifierPlugin:
    cfg = {"kind": "library", "config": CONFIG, "_adapter": FixedAdapter(mapping)}
    return VerifierPlugin(cfg, None)


class VerifierWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = datasets.aqua.load_repo("test")

    def test_field_mapping(self):
        outcome = _plugin({"D": 0.9, "B": 0.2}).run(
            self.questions[0], {"stage_id": "verify", "paths": _paths(["D", "B", "D"])}, None)
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.status, "ok")
        self.assertEqual(outcome.answer, "D")
        self.assertAlmostEqual(outcome.confidence["max_path_score"], 0.9)
        self.assertAlmostEqual(outcome.confidence["margin"], 0.8)  # (1.8-0.2)/2.0
        self.assertEqual(outcome.tokens["total"], 6)  # 3 条路径 × 2
        self.assertFalse(outcome.extra["mock"])

    def test_invalid_scores_become_no_valid_path(self):
        outcome = _plugin({}).run(
            self.questions[0], {"stage_id": "verify", "paths": _paths(["D", "B"])}, None)
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.status, "no_valid_path")
        self.assertIsNone(outcome.answer)

    def test_missing_adapter_degrades_instead_of_crashing(self):
        """没有权重时 Verifier 会抛 RuntimeError，Runner 必须降级并保留上一阶段答案。"""
        policy = Policy(
            name="wiring_degrade",
            steps=[Step(id="debate", use="debate", params={"rounds": 2}),
                   Step(id="verify", use="verifier")],
            sources={
                "debate": {"source": {"kind": "archive",
                                      "path": "Multi-Agent-Debate/runs/test_both"},
                           "budget": 1024},
                "verifier": {"kind": "library", "config": CONFIG},
            },
        )
        ctx = build_context(policy)
        try:
            result = Runner(policy, ctx).run_question(self.questions[17])
        finally:
            ctx.close()
        verify_stage = next(s for s in result.stages if s["stage"] == "verify")
        self.assertEqual(verify_stage["status"], "error")
        self.assertEqual(result.source, "debate")
        self.assertTrue(any("verify" in item for item in result.fallbacks))

    def test_verifier_can_override_debate_answer(self):
        """端到端：第 67 题辩论多数是 A（gold 是 B），verifier 给 B 高分 → 必须改判为 B。"""
        policy = Policy(
            name="wiring_override",
            steps=[Step(id="debate", use="debate", params={"rounds": 2}),
                   Step(id="verify", use="verifier")],
            sources={
                "debate": {"source": {"kind": "archive",
                                      "path": "Multi-Agent-Debate/runs/test_both"},
                           "budget": 1024},
                "verifier": {"kind": "library", "config": CONFIG,
                             "_adapter": FixedAdapter({"B": 0.95, "A": 0.10})},
            },
        )
        ctx = build_context(policy)
        try:
            result = Runner(policy, ctx).run_question(self.questions[67])
        finally:
            ctx.close()
        debate_stage = next(s for s in result.stages if s["stage"] == "debate")
        self.assertEqual(debate_stage["answer"], "A")      # 辩论的多数票
        self.assertEqual(result.answer, "B")               # 验证器改判
        self.assertEqual(result.source, "verify")
        self.assertTrue(result.correct)                    # gold 恰好是 B


if __name__ == "__main__":
    unittest.main()
