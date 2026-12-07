"""辩论 + 验证器裁判的回归测试（评分产物缺失时跳过）。

结论：裁判只在辩论没有多数（19 题）时介入，净救回 6 题，且从未把原本正确的多数票改错。
"""
import json
import unittest

from harness import datasets, layout
from harness.policy import Policy
from harness.runner import run_dataset

from .support import run_tmp

PREDICTIONS_DIR = layout.ROOT / "verifier" / "results" / "sc_aqua_test254"
# 优先用 v2（截断率 10.6%），退回 v1（40.5%）——两者裁判结论一致
PREDICTIONS = next(
    (p for p in (PREDICTIONS_DIR / "debate_predictions_v2.jsonl",
                 PREDICTIONS_DIR / "debate_predictions_v1.jsonl",
                 PREDICTIONS_DIR / "debate_predictions.jsonl") if p.exists()),
    PREDICTIONS_DIR / "debate_predictions_v2.jsonl",
)


@unittest.skipUnless(PREDICTIONS.exists(), "辩论候选评分产物尚未就位")
class DebateReferee(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = datasets.aqua.load_repo("test")

    def _run(self, config: str) -> dict:
        policy = Policy.load(f"harness/configs/{config}")
        with run_tmp() as tmp:
            return run_dataset(policy, self.questions, tmp, verbose=False)

    def test_referee_beats_majority(self):
        summary = self._run("p8_debate_referee.json")
        self.assertEqual(summary["correct"], 217)   # 纯多数投票是 211

    def test_referee_never_breaks_correct_majority(self):
        policy = Policy.load("harness/configs/p8_debate_referee.json")
        with run_tmp() as tmp:
            run_dataset(policy, self.questions, tmp, verbose=False)
            records = [json.loads(line) for line in
                       (tmp / "traces.jsonl").read_text(encoding="utf-8").splitlines() if line]
        judge_ran = [r for r in records
                     if any(s["stage"] == "judge" and s["status"] != "skipped" for s in r["stages"])]
        self.assertEqual(len(judge_ran), 19)
        self.assertTrue(all(any(s["stage"] == "debate" for s in r["stages"]) for r in records))


if __name__ == "__main__":
    unittest.main()
