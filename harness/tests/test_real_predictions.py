"""真实评分产物回归测试（文件不存在时跳过）。

verifier 同学交付的产物路径：`verifier/results/sc_aqua_test254/n10_predictions.jsonl`。
这里检查它的形状，以及 harness 的 `PredictionsScorer` 能否正确回放。
"""
import json
import unittest

from harness import datasets, layout
from harness.contracts import Path
from harness.plugins.verifier import PredictionsScorer

N10 = layout.ROOT / "verifier" / "results" / "sc_aqua_test254" / "n10_predictions.jsonl"


@unittest.skipUnless(N10.exists(), "n10 评分产物尚未就位")
class RealPredictions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(line) for line in N10.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
        cls.questions = datasets.aqua.load_repo("test")

    def test_shape(self):
        self.assertEqual(len(self.rows), 254)
        self.assertEqual(len({row["id"] for row in self.rows}), 254)
        result = self.rows[0]["result"]
        for key in ("path_scores", "confidence", "status", "answer"):
            self.assertIn(key, result)

    def test_scorer_replays_real_scores(self):
        scorer = PredictionsScorer(str(N10))
        question = self.questions[0]
        paths = [Path(path_id=f"sc_{i:02d}", reasoning="Step 1: x.", answer=None,
                      prompt_id="sc_4shot_t14") for i in range(10)]
        outcome = scorer.score(question, paths)
        self.assertTrue(outcome.ok)
        self.assertIsNotNone(outcome.answer)
        self.assertTrue(outcome.cost_known)
        self.assertEqual(outcome.extra["matched_paths"], 10)


if __name__ == "__main__":
    unittest.main()
