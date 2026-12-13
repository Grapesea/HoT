"""Debate 协议一致性测试：确保复刻的解析/摘录规则与存档一致。"""
import json
import unittest

from harness import layout
from harness.contracts import majority_at_least_two
from harness.plugins.debate import EXCERPT_BYTES, excerpt, parse_final


class TestProtocol(unittest.TestCase):
    def test_parse_final_plain(self):
        self.assertEqual(parse_final("reasoning...\nFINAL: D"), "D")

    def test_parse_final_with_markdown(self):
        self.assertEqual(parse_final("...\n**FINAL: A**"), "A")

    def test_parse_final_absent(self):
        self.assertIsNone(parse_final("no answer here"))

    def test_excerpt_bounds(self):
        text = "x" * (EXCERPT_BYTES * 3)
        result = excerpt(text)
        self.assertIn("[...]", result)
        self.assertLessEqual(len(result.encode()), EXCERPT_BYTES + 10)

    def test_archive_agrees_with_stored_votes(self):
        """用存档里的 first_vote/final_vote 反查我们的多数规则。"""
        root = layout.resolve(layout.DEBATE_ARCHIVE) / "1024"
        for row in range(12):
            record = json.loads((root / f"item_{row:04d}.json").read_text(encoding="utf-8"))
            for index, expected in enumerate((record.get("first_vote"), record.get("final_vote"))):
                answers = [item.get("choice") for item in record["rounds"][index]]
                self.assertEqual(majority_at_least_two(answers), expected,
                                 msg=f"item {row} round {index + 1}")


if __name__ == "__main__":
    unittest.main()
