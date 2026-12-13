import unittest

from evaluate_aqua import evaluate


class AquaEvaluationTests(unittest.TestCase):
    def test_reports_accuracy_parse_failures_and_missing_ids(self):
        ground_truths = {
            "aqua-test-000000": "A",
            "aqua-test-000001": "B",
            "aqua-test-000002": "C",
            "aqua-test-000003": "D",
        }
        predictions = {
            "aqua-test-000000": "The answer is (A).",
            "aqua-test-000001": "The answer is (C).",
            "aqua-test-000002": "No option.",
        }

        report = evaluate(ground_truths, predictions)

        self.assertEqual(report["correct"], 1)
        self.assertEqual(report["accuracy"], 0.25)
        self.assertEqual(report["n_parsed"], 2)
        self.assertEqual(report["n_parse_failed"], 1)
        self.assertEqual(report["n_missing"], 1)
        self.assertEqual(report["confusion"]["B"]["C"], 1)
        self.assertEqual(report["confusion"]["D"]["invalid"], 1)

    def test_accepts_list_predictions(self):
        report = evaluate({"q": "E"}, {"q": ["E"]})
        self.assertEqual(report["correct"], 1)
        self.assertEqual(report["n_parsed"], 1)


if __name__ == "__main__":
    unittest.main()
