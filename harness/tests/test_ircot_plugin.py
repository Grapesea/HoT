"""IRCoT 适配器测试：prediction 文件（{qid: 文本}）的解析与答案归一化。"""
import json
import os
import time
import unittest

from harness import datasets
from harness.plugins.ircot import IrcotPredictions, normalise_choice
from harness.policy import Policy, Step
from harness.runner import Runner, build_context

from .support import run_tmp

PREDICTIONS = {
    "aqua-test-000000": "Two plus two is four.\nThe answer is (D).",
    "aqua-test-000001": "这里没有给出选项，只有一句推理。",
    "aqua-test-000002": "Final answer: B",
}


class IrcotPredictionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = datasets.aqua.load_repo("test")

    def test_maps_by_row_and_normalises_answer(self):
        with run_tmp() as tmp:
            path = tmp / "prediction__qa_aqua_test.json"
            path.write_text(json.dumps(PREDICTIONS), encoding="utf-8")
            source = IrcotPredictions(str(path))
            first = source.run(self.questions[0], {})
            second = source.run(self.questions[1], {})
            third = source.run(self.questions[2], {})
        self.assertTrue(first.ok)
        self.assertEqual(first.answer, "D")
        self.assertIn("Two plus two", first.paths[0].reasoning)
        self.assertIsNone(second.answer)          # 没有明确选项，不能瞎猜
        self.assertEqual(third.answer, "B")

    def test_directory_picks_latest_prediction(self):
        with run_tmp() as tmp:
            older = tmp / "prediction__a.json"
            newer = tmp / "prediction__b.json"
            older.write_text(json.dumps(PREDICTIONS), encoding="utf-8")
            newer.write_text(json.dumps({"aqua-test-000000": "The answer is (A)."}),
                             encoding="utf-8")
            stamp = time.time()
            os.utime(older, (stamp - 60, stamp - 60))
            os.utime(newer, (stamp, stamp))
            source = IrcotPredictions(str(tmp))
        self.assertEqual(source.file.name, "prediction__b.json")
        self.assertEqual(source.run(self.questions[0], {}).answer, "A")

    def test_missing_question_is_reported(self):
        with run_tmp() as tmp:
            path = tmp / "prediction__x.json"
            path.write_text(json.dumps(PREDICTIONS), encoding="utf-8")
            source = IrcotPredictions(str(path))
            outcome = source.run(self.questions[200], {})
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.status, "error")

    def test_directory_with_archived_predictions(self):
        """ircot/results/<run>/ 的归档写法：目录下只有一个 predictions.json。"""
        with run_tmp() as tmp:
            (tmp / "predictions.json").write_text(json.dumps(PREDICTIONS), encoding="utf-8")
            source = IrcotPredictions(str(tmp))
        self.assertEqual(source.file.name, "predictions.json")
        self.assertEqual(source.run(self.questions[0], {}).answer, "D")

    def test_normalise_choice_matches_module_rules(self):
        self.assertEqual(normalise_choice("The correct choice is option D."), "D")
        self.assertEqual(normalise_choice("The answer is a number."), None)
        self.assertEqual(normalise_choice("E"), "E")


class IrcotPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = datasets.aqua.load_repo("test")

    def test_end_to_end_policy(self):
        with run_tmp() as tmp:
            path = tmp / "prediction__aqua.json"
            path.write_text(json.dumps(PREDICTIONS), encoding="utf-8")
            policy = Policy(name="ircot_smoke",
                            steps=[Step(id="ircot", use="ircot")],
                            sources={"ircot": {"source": {"kind": "predictions",
                                                          "path": str(path)}}})
            ctx = build_context(policy)
            try:
                result = Runner(policy, ctx).run_question(self.questions[0])
            finally:
                ctx.close()
        self.assertEqual(result.answer, "D")
        self.assertEqual(result.source, "ircot")

    def test_shipped_config_parses(self):
        policy = Policy.load("harness/configs/p6_ircot.json")
        self.assertEqual(policy.steps[0].use, "ircot")


if __name__ == "__main__":
    unittest.main()
