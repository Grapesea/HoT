import unittest

from metrics.aqua_choice import normalize_choice
from processing_scripts.process_aqua import convert_instance


class AquaConversionTests(unittest.TestCase):
    def test_convert_instance_matches_ircot_reader_contract(self):
        raw = {
            "question": "What is 2 + 2?",
            "options": ["A)1", "B)2", "C)3", "D)4", "E)5"],
            "rationale": "Two plus two is four.",
            "correct": "D",
        }

        converted = convert_instance(raw, "dev", 7)

        self.assertEqual(converted["question_id"], "aqua-dev-000007")
        self.assertEqual(
            converted["question_text"],
            "What is 2 + 2?\nAnswer Choices: (a) 1 (b) 2 (c) 3 (d) 4 (e) 5",
        )
        self.assertEqual(converted["answers_objects"][0]["spans"], ["D"])
        self.assertEqual(converted["contexts"], [])


class AquaChoiceTests(unittest.TestCase):
    def test_explicit_choices(self):
        cases = {
            "The answer is (b).": "B",
            "Final answer: C.": "C",
            "The correct choice is option D.": "D",
            "E": "E",
            "The answer is (A), but the final answer is (B).": "B",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(normalize_choice(text), expected)

    def test_non_choice_is_not_inferred(self):
        self.assertEqual(normalize_choice("The answer is a number."), "")
        self.assertEqual(normalize_choice("No answer."), "")


if __name__ == "__main__":
    unittest.main()
