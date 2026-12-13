"""第 4 个模块的插槽测试：缺它时管线必须照常跑通，且阶段可被记录。"""
import json
import unittest
from pathlib import Path

from harness import datasets
from harness.plugins import REGISTRY
from harness.plugins.retrieval import NullRetriever, Passage
from harness.policy import Policy
from harness.runner import run_dataset

from .support import run_tmp


class RetrievalSlot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = datasets.aqua.load_repo("test")

    def test_registry_has_slot(self):
        self.assertIn("retrieval", REGISTRY)

    def test_null_retriever_returns_empty_passages(self):
        outcome = NullRetriever({}, None).run(self.questions[0], {"stage_id": "retrieval"}, None)
        self.assertEqual(outcome.kind, "retriever")
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.extra["passages"], [])
        self.assertFalse(outcome.extra["implemented"])

    def test_policy_with_slot_runs_end_to_end(self):
        policy = Policy.load("harness/configs/p5_retrieval_slot.json")
        with run_tmp() as tmp:
            summary = run_dataset(policy, self.questions, tmp, limit=20, verbose=False)
            records = [json.loads(line) for line in
                       Path(tmp, "traces.jsonl").read_text(encoding="utf-8").splitlines() if line]
        self.assertEqual(summary["questions"], 20)
        first = records[0]["stages"][0]
        self.assertEqual(first["stage"], "retrieval")
        self.assertEqual(first["status"], "ok")

    def test_passage_shape(self):
        passage = Passage(text="同类型题：平均速度", source="dev_0123", score=0.81)
        self.assertEqual(passage.source, "dev_0123")


if __name__ == "__main__":
    unittest.main()
