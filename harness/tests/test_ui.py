import unittest

from harness.policy import Policy
from harness.ui import ROUTES, build_live_question, get_route


class RouteRegistry(unittest.TestCase):
    def test_numbers_and_keys_are_unique(self):
        self.assertEqual([route.number for route in ROUTES], list(range(1, len(ROUTES) + 1)))
        self.assertEqual(len({route.key for route in ROUTES}), len(ROUTES))

    def test_route_can_be_selected_by_number_or_key(self):
        self.assertEqual(get_route("3"), get_route("cascade"))
        with self.assertRaises(ValueError):
            get_route("missing")

    def test_every_route_policy_loads(self):
        for route in ROUTES:
            policy = Policy.load(route.policy)
            self.assertTrue(policy.steps)


class LiveQuestionInput(unittest.TestCase):
    def test_normalises_choices_and_supports_open_questions(self):
        choice = build_live_question("13 × 17?", ["A) 211", "B) 221"], 1)
        self.assertEqual(choice.options, {"A": "211", "B": "221"})

        open_question = build_live_question("解释勾股定理", [], 2)
        self.assertIsNone(open_question.options)
        self.assertEqual(open_question.id, "ui_0002")


if __name__ == "__main__":
    unittest.main()
