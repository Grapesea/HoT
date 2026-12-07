import unittest

from harness.contracts import Path, Question, majority_at_least_two, vote
from harness.datasets.aqua import normalise_options


class TestOptions(unittest.TestCase):
    def test_list_form(self):
        self.assertEqual(
            normalise_options(["A)21", "B)30", "C)31", "D)32", "E)None of the above"]),
            {"A": "21", "B": "30", "C": "31", "D": "32", "E": "None of the above"},
        )

    def test_dict_form_is_normalised(self):
        self.assertEqual(normalise_options({"a": " 1 ", "B": "2"}), {"A": "1", "B": "2"})

    def test_missing_prefix_falls_back_to_position(self):
        self.assertEqual(normalise_options(["one", "two"])["A"], "one")


class TestVote(unittest.TestCase):
    def test_clear_winner(self):
        paths = [Path("p1", answer="D"), Path("p2", answer="D"), Path("p3", answer="B")]
        stats = vote(paths)
        self.assertEqual(stats["answer"], "D")
        self.assertFalse(stats["tie"])
        self.assertAlmostEqual(stats["top1_share"], 2 / 3)

    def test_tie_abstains(self):
        paths = [Path("p1", answer="D"), Path("p2", answer="B")]
        stats = vote(paths)
        self.assertIsNone(stats["answer"])
        self.assertTrue(stats["tie"])

    def test_unparsed_paths_do_not_vote(self):
        paths = [Path("p1", answer=None), Path("p2", answer=None)]
        stats = vote(paths)
        self.assertIsNone(stats["answer"])
        self.assertEqual(stats["n"], 0)


class TestDebateMajority(unittest.TestCase):
    def test_two_of_three(self):
        self.assertEqual(majority_at_least_two(["D", "D", None]), "D")

    def test_one_of_three_is_not_majority(self):
        self.assertIsNone(majority_at_least_two(["D", "B", None]))


class TestVerifierPayload(unittest.TestCase):
    def test_shapes_match_verifier_module(self):
        question = Question(id="aqua_test_0000", text="q", options={"A": "1"},
                            gold="A", meta={"row": 0})
        self.assertEqual(question.to_verifier(),
                         {"id": "aqua_test_0000", "question": "q", "options": {"A": "1"}})
        path = Path("sc_00", reasoning="rationale", answer="A", prompt_id="sc_4shot_t14")
        self.assertEqual(set(path.to_verifier()), {"path_id", "prompt_id", "reasoning", "answer"})


if __name__ == "__main__":
    unittest.main()
