"""配套脚本测试：候选转换成 verifier 能吃的格式（文件不存在时跳过）。"""
import json
import unittest

from harness import layout


def _read(name: str):
    path = layout.ROOT / "verifier" / "exports" / name
    if not path.exists():
        raise unittest.SkipTest(f"{name} 尚未生成")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class VerifierInputExport(unittest.TestCase):
    def test_sc10_schema(self):
        rows = _read("candidates_sc10.jsonl")
        self.assertEqual(len(rows), 254)
        self.assertEqual(set(rows[0]), {"question", "paths"})
        self.assertEqual(set(rows[0]["question"]), {"id", "question", "options"})
        self.assertEqual(len(rows[0]["paths"]), 10)
        self.assertNotIn("gold", json.dumps(rows[0]).lower())

    def test_debate_schema(self):
        rows = _read("candidates_debate.jsonl")
        self.assertEqual(len(rows), 254)
        self.assertEqual(len(rows[0]["paths"]), 3)

    def test_labels_are_separate(self):
        labels = _read("labels_sc10.jsonl")
        self.assertEqual(len(labels), 254)
        self.assertEqual(set(labels[0]), {"id", "answer"})


if __name__ == "__main__":
    unittest.main()
