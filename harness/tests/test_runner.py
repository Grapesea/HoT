"""编排行为测试：回退、门控跳过、断点续跑。"""
import json
import unittest
from pathlib import Path

from harness import datasets
from harness.policy import Policy
from harness.runner import run_dataset

from .support import run_tmp


def _records(run_dir: Path) -> list[dict]:
    text = Path(run_dir, "traces.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


class RunnerBehaviour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = datasets.aqua.load_repo("test")

    def test_verifier_without_reasoning_falls_back_to_sc(self):
        """存档 SC 只有答案没有原文，Verifier 会返回 no_valid_path，必须回退到 SC。"""
        policy = Policy.load("harness/configs/p2_verify.json")
        with run_tmp() as tmp:
            summary = run_dataset(policy, self.questions, tmp, limit=20, verbose=False)
            records = _records(tmp)
        self.assertEqual(summary["questions"], 20)
        self.assertGreater(summary["fallback_events"], 0)
        self.assertTrue(all(record["fallbacks"] for record in records))
        self.assertEqual(records[0]["source"], "sc10")
        self.assertIsNotNone(records[0]["answer"])

    def test_cascade_skips_verification_on_agreement(self):
        """高共识的题必须跳过 verify；有分歧的题必须触发 verify。"""
        policy = Policy.load("harness/configs/p3_cascade.json")
        with run_tmp() as tmp:
            run_dataset(policy, self.questions, tmp, limit=60, verbose=False)
            records = _records(tmp)
        skipped = sum(
            1 for record in records
            if next(s for s in record["stages"] if s["stage"] == "verify")["status"] == "skipped"
        )
        ran = len(records) - skipped
        self.assertGreater(skipped, 0, "应当有高共识题被跳过")
        self.assertGreater(ran, 0, "应当有分歧题触发验证")

    def test_resume_does_not_duplicate(self):
        policy = Policy.load("harness/configs/p1_sc10.json")
        with run_tmp() as tmp:
            run_dataset(policy, self.questions, tmp, limit=5, verbose=False)
            run_dataset(policy, self.questions, tmp, limit=5, verbose=False)
            records = _records(tmp)
        self.assertEqual(len(records), 5)


if __name__ == "__main__":
    unittest.main()
