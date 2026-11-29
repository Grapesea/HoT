"""Regression tests for the question-aware AQuA score readout."""
import unittest

from self_consistency.parser import TargetChoiceParser


PROMPT = """Q: How many keystrokes are needed to type numbers from 1 to 500?
Answer Choices: (a) 1156 (b) 1392 (c) 1480 (d) 1562 (e) 1788
A: Count the digits. The answer is (b).
Q: What is the area of triangle ABE?
Answer Choices: (a) 5.5 (b) 6 (c) 7 (d) 8 (e) None
A:"""


class ParseChoiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = TargetChoiceParser(PROMPT)

    def check(self, text, answer, *, finish="stop", reason=None):
        decision = self.parser.parse(text, finish)
        self.assertEqual(decision.answer, answer, text)
        if reason:
            self.assertEqual(decision.reason, reason, text)

    def test_formatting(self):
        for text, answer in [(r"> **(e) None**", "E"), (r"$$\boxed{\text{(b)}\ 6}$$", "B"),
                             ("Final answer: C.", "C"), ("Option D", "D"), ("Answer: B because the result is six.", "B"),
                             ("The answer is (d) 8. The answer is (d) 8.", "D")]:
            with self.subTest(text=text):
                self.check(text, answer)

    def test_no_implicit_letter(self):
        for text in ["The answer is a number.", "The answer is a rational number.",
                     "Final answer: 6", "Answer: None of the above.", "No answer.",
                     "The answer is (A) or (B).", "Answer: (A) — No, that's wrong.",
                     "Maybe the answer is (A).", "I don't think the answer is (B).",
                     "Answer: (B)?", "The answer is (b), but that is incorrect.",
                     "Final answer:\n(a) 5.5\n(b) 6\n(c) 7\n(d) 8\n(e) None"]:
            with self.subTest(text=text):
                self.check(text, None)

    def test_final_choice_and_correction(self):
        self.check("A possibility is (a). Actually, the answer is (b).", "B")
        self.check("Final answer:\n(a) 5.5 (Incorrect, the correct answer is:)\n(b) 6", "B")
        self.check("Final answer:\n(a) 5.5\n(b) 6\n(c) 7\n(d) 8\n(e) None\n(b) 6", "B")
        self.check("Final answer: (b) 6 (Correction: The correct answer is 6)", "B")
        self.check("Final answer: (b) 6 (Correction: The correct answer is 7)", None)
        self.check("(e) None (since the result is not listed).", "E")
        self.check("(b) 6 (assuming the question intended a different value).", None)
        self.check("The answer is (a) 123.", "A")  # Never repair the model's declared letter using its arithmetic.

    def test_scope_and_finish(self):
        foreign = "The total number of keystrokes from 1 to 500 is 1392. The answer is (b)."
        self.check(foreign, None, reason="off_target")
        self.check("The area of triangle ABE is 7. The answer is (c).\n" + foreign,
                   "C", reason="target_before_switch")
        self.check("Final answer: C.\n" + foreign, "C", reason="target_before_switch")
        self.check(foreign + "\nThe area of triangle ABE is 8.\nFinal answer: (d).", "D")
        self.check("Some arithmetic.\nQuestion: How many birds are in a cage?\nThe answer is A.",
                   None, reason="off_target")
        self.check("Final answer: A\nWait, let me try again.\n" + foreign, None)
        self.check("The answer is (B).", None, finish="length", reason="length_limit")


if __name__ == "__main__":
    unittest.main()
