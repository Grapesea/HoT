"""新数据源测试：候选原文（SC 导出）、真实评分回放、外部插件加载。

对应两名组员要交付的两份产物（见 harness/README.md §13 的任务卡）：
  - `self-consistency/exports/sc_test_n10_candidates.jsonl`
  - `verifier/exports/predictions_*.jsonl`
这里用同格式的合成文件验证加载与映射逻辑，真实文件到位后直接换路径即可。
"""
import json
import unittest
from pathlib import Path

from harness import datasets
from harness.contracts import Path as HPath
from harness.plugins.self_consistency import ScCandidates
from harness.plugins.verifier import PredictionsScorer
from harness.policy import Policy, Step
from harness.runner import Runner, build_context

from .support import run_tmp

CANDIDATES = [
    {"id": "aqua_test_0000", "paths": [
        {"path_id": "sc_00", "prompt_id": "sc_4shot_t14", "reasoning": "Step 1: 1+1=2.",
         "answer": "D", "output_tokens": 11},
        {"path_id": "sc_01", "prompt_id": "sc_4shot_t14", "reasoning": "Step 1: 2+2=5.",
         "answer": "B", "output_tokens": 13},
    ]},
    {"id": "aqua_test_0001", "paths": [
        {"path_id": "sc_00", "reasoning": "Step 1: total is 7.", "answer": "D", "output_tokens": 20},
        {"path_id": "sc_01", "reasoning": "Step 1: total is 8.", "answer": "B", "output_tokens": 21},
    ]},
    {"id": "aqua_test_0002", "paths": [
        {"path_id": "sc_00", "reasoning": "Step 1: only one path.", "answer": "E",
         "output_tokens": 5},
    ]},
]

PREDICTIONS = [
    {"id": "aqua_test_0000", "result": {
        "status": "ok", "answer": "D",
        "confidence": {"top1_share": 0.9, "margin": 0.8, "max_path_score": 0.9},
        "path_scores": [
            {"path_id": "sc_00", "answer": "D", "path_score": 0.9, "status": "ok"},
            {"path_id": "sc_01", "answer": "B", "path_score": 0.1, "status": "ok"},
        ],
        "token_usage": {"prompt_tokens": 100, "completion_tokens": 50,
                        "total_tokens": 150, "n_scored_paths": 2},
    }},
    {"id": "aqua_test_0001", "result": {
        "status": "ok", "answer": "B",  # 与 SC 的多数票 D 不同：验证器改判
        "confidence": {"top1_share": 0.95, "margin": 0.75, "max_path_score": 0.95},
        "path_scores": [
            {"path_id": "sc_00", "answer": "D", "path_score": 0.2, "status": "ok"},
            {"path_id": "sc_01", "answer": "B", "path_score": 0.95, "status": "ok"},
        ],
        "token_usage": {"prompt_tokens": 90, "completion_tokens": 40,
                        "total_tokens": 130, "n_scored_paths": 2},
    }},
    {"id": "aqua_test_0002", "result": {
        "status": "no_valid_path", "answer": None,
        "confidence": {"top1_share": 0.0, "margin": 0.0, "max_path_score": 0.0},
        "path_scores": [{"path_id": "sc_00", "answer": "E", "path_score": None,
                         "status": "empty_reasoning"}],
    }},
]

DUMMY_PLUGIN = '''
from harness.contracts import StageOutcome

class DummyReasoner:
    name = "dummy"
    kind = "reasoner"

    def __init__(self, config, ctx):
        self.config = config

    def run(self, question, params, ctx):
        return StageOutcome(stage=params.get("stage_id", "dummy"), kind="reasoner",
                            ok=True, answer="A", confidence={"top1_share": 1.0},
                            extra={"config": self.config})
'''


def _write(path: Path, rows) -> Path:
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                    encoding="utf-8")
    return path


class CandidateSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = datasets.aqua.load_repo("test")

    def test_keeps_reasoning_and_counts_tokens(self):
        with run_tmp() as tmp:
            source = ScCandidates(str(_write(tmp / "cand.jsonl", CANDIDATES)))
            outcome = source.run(self.questions[0], {})
        self.assertTrue(outcome.ok)
        self.assertTrue(outcome.paths[0].reasoning)
        self.assertEqual([p.answer for p in outcome.paths], ["D", "B"])
        self.assertEqual(outcome.answer, None)  # 1:1 平票 → 弃权
        self.assertEqual(outcome.tokens["completion"], 24)
        self.assertTrue(outcome.cost_known)

    def test_missing_question_is_reported(self):
        with run_tmp() as tmp:
            source = ScCandidates(str(_write(tmp / "cand.jsonl", CANDIDATES)))
            outcome = source.run(self.questions[9], {})
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.status, "error")


class PredictionSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = datasets.aqua.load_repo("test")

    def _paths(self, answers=("D", "B")):
        return [HPath(f"sc_{i:02d}", reasoning="Step 1: x.", answer=a,
                      prompt_id="sc_4shot_t14") for i, a in enumerate(answers)]

    def test_maps_scores_and_tokens(self):
        with run_tmp() as tmp:
            scorer = PredictionsScorer(str(_write(tmp / "pred.jsonl", PREDICTIONS)))
            paths = self._paths()
            outcome = scorer.score(self.questions[1], paths)
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.answer, "B")          # 验证器改判
        self.assertEqual(outcome.confidence["margin"], 0.75)
        self.assertEqual(outcome.tokens["total"], 130)
        self.assertTrue(outcome.cost_known)
        self.assertEqual(paths[1].meta["path_score"], 0.95)

    def test_no_valid_path_is_not_an_answer(self):
        with run_tmp() as tmp:
            scorer = PredictionsScorer(str(_write(tmp / "pred.jsonl", PREDICTIONS)))
            outcome = scorer.score(self.questions[2], self._paths(("E",)))
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.status, "no_valid_path")
        self.assertIsNone(outcome.answer)
        self.assertFalse(outcome.cost_known)

    def test_missing_artifact_fails_loudly(self):
        with run_tmp() as tmp:
            with self.assertRaises(FileNotFoundError):
                PredictionsScorer(str(tmp / "nope.jsonl"))


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = datasets.aqua.load_repo("test")

    def test_candidates_plus_predictions(self):
        with run_tmp() as tmp:
            candidates = _write(tmp / "cand.jsonl", CANDIDATES)
            predictions = _write(tmp / "pred.jsonl", PREDICTIONS)
            policy = Policy(
                name="real_artifacts",
                steps=[Step(id="sc10", use="self_consistency", params={"n": 10}),
                       Step(id="verify", use="verifier")],
                sources={
                    "self_consistency": {"source": {"kind": "candidates",
                                                    "path": str(candidates)}},
                    "verifier": {"kind": "predictions", "path": str(predictions)},
                },
            )
            ctx = build_context(policy)
            try:
                runner = Runner(policy, ctx)
                results = [runner.run_question(q) for q in self.questions[:3]]
            finally:
                ctx.close()

        # 第 0 题：SC 平票弃权，验证器给出 D
        self.assertEqual(results[0].answer, "D")
        self.assertEqual(results[0].source, "verify")
        # 第 1 题：SC 是 D，验证器依据分数改判为 B
        self.assertEqual(results[1].answer, "B")
        # 第 2 题：没有有效评分 → 回退到 SC 的 E
        self.assertEqual(results[2].answer, "E")
        self.assertTrue(any("verify" in item for item in results[2].fallbacks))


class ExternalPlugin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = datasets.aqua.load_repo("test")

    def test_same_plugin_type_two_instances(self):
        """同一个插件类型要能有两个实例（SC 候选的评分 / 辩论候选的评分各一份）。"""
        policy = Policy(
            name="multi_instance",
            steps=[Step(id="a", use="v1"), Step(id="b", use="v2")],
            sources={"v1": {"plugin": "verifier", "kind": "mock", "seed": "one"},
                     "v2": {"plugin": "verifier", "kind": "mock", "seed": "two"}},
        )
        ctx = build_context(policy)
        try:
            self.assertEqual(set(ctx.plugins), {"v1", "v2"})
            self.assertIsNot(ctx.plugins["v1"], ctx.plugins["v2"])
        finally:
            ctx.close()

    def test_real_policy_configs_parse(self):
        for name in ("p1_sc_candidates", "p2_verify_real", "p3_cascade_real"):
            policy = Policy.load(f"harness/configs/{name}.json")
            self.assertTrue(policy.steps)

    def test_loading_from_a_directory(self):
        with run_tmp() as tmp:
            (tmp / "dummy_plugin.py").write_text(DUMMY_PLUGIN, encoding="utf-8")
            policy = Policy(
                name="external",
                steps=[Step(id="dummy", use="dummy")],
                sources={"dummy": {"kind": "external", "path": str(tmp),
                                   "module": "dummy_plugin", "class": "DummyReasoner",
                                   "config": {"k": 3}}},
            )
            ctx = build_context(policy)
            try:
                result = Runner(policy, ctx).run_question(self.questions[0])
            finally:
                ctx.close()
        self.assertEqual(result.answer, "A")
        self.assertEqual(result.stages[0]["extra"]["config"], {"k": 3})


if __name__ == "__main__":
    unittest.main()
