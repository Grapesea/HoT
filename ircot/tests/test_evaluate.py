import unittest

from evaluate import evaluate_by_dicts


class AnswerEvaluationTests(unittest.TestCase):
    def test_choice_prediction_accepts_plain_strings(self):
        metrics = evaluate_by_dicts(
            "choice",
            {"q1": ["B"]},
            {"q1": "The answer is (b)."},
        )
        self.assertEqual(metrics["em"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
