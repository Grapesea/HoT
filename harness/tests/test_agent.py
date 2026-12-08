import unittest

from harness.contracts import Question
from harness.plugins.agent import AgentLive, parse_agent_answer
from harness.plugins.self_consistency import ScLive


class FakeBackend:
    def __init__(self, text: str, reasoning: str = "先分析，再验证。"):
        self.text = text
        self.reasoning = reasoning
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, "kwargs": kwargs})
        return {
            "text": self.text,
            "reasoning": self.reasoning,
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 20, "completion_tokens": 30, "total_tokens": 50},
            "latency_ms": 12,
            "model": "fake-qwen",
        }


class AgentAnswerParsing(unittest.TestCase):
    def test_choice_requires_a_declared_valid_option(self):
        options = {"A": "21", "B": "30", "C": "31", "D": "32"}
        self.assertEqual(parse_agent_answer("计算过程...\nFINAL: D", options), "D")
        self.assertIsNone(parse_agent_answer("计算过程...\nFINAL: 32", options))
        self.assertIsNone(parse_agent_answer("没有最终行", options))

    def test_open_answer_keeps_final_text(self):
        self.assertEqual(parse_agent_answer("分析...\nFINAL: 221", None), "221")


class AgentLiveBehaviour(unittest.TestCase):
    def test_returns_reasoning_and_choice(self):
        backend = FakeBackend("13 × 17 = 221，所以选 D。\nFINAL: D")
        plugin = AgentLive(backend, {"max_tokens": 512, "enable_thinking": True})
        question = Question(
            id="interactive_0000",
            text="13 × 17 等于多少？",
            options={"A": "21", "B": "30", "C": "31", "D": "221"},
        )

        outcome = plugin.run(question, {})

        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.answer, "D")
        self.assertEqual(outcome.extra["reasoning"], "先分析，再验证。")
        self.assertEqual(outcome.paths[0].reasoning, "先分析，再验证。")
        self.assertTrue(backend.calls[0]["kwargs"]["enable_thinking"])

    def test_open_question_does_not_require_options(self):
        backend = FakeBackend("答案的简要说明。\nFINAL: 221")
        plugin = AgentLive(backend, {})
        question = Question(id="interactive_0001", text="13 × 17 等于多少？")

        outcome = plugin.run(question, {})

        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.answer, "221")


class LiveSelfConsistency(unittest.TestCase):
    def test_five_choices_keep_the_original_aqua_parser(self):
        plugin = ScLive(FakeBackend("The answer is (d)."))
        question = Question(
            id="interactive_0004",
            text="13 × 17 等于多少？",
            options={"A": "211", "B": "220", "C": "220.5", "D": "221", "E": "None"},
        )

        outcome = plugin.run(question, {"n": 1, "max_tokens": 128})

        self.assertEqual(outcome.answer, "D")

    def test_accepts_fewer_than_five_choices(self):
        plugin = ScLive(FakeBackend("The answer is (b)."))
        question = Question(
            id="interactive_0002",
            text="13 × 17 等于多少？",
            options={"A": "211", "B": "221"},
        )

        prompt = plugin._prompt(question, None)
        outcome = plugin.run(question, {"n": 1, "max_tokens": 128})

        self.assertIn("13 × 17 等于多少？", prompt)
        self.assertIn("(a) 211 (b) 221", prompt)
        self.assertEqual(outcome.answer, "B")

    def test_parses_chinese_final_choice(self):
        plugin = ScLive(FakeBackend("计算得到 221，所以答案是 C。"))
        question = Question(
            id="interactive_0003",
            text="13 × 17 等于多少？",
            options={"A": "211", "B": "220", "C": "221", "D": "222"},
        )

        outcome = plugin.run(question, {"n": 1, "max_tokens": 128})

        self.assertEqual(outcome.answer, "C")


if __name__ == "__main__":
    unittest.main()
