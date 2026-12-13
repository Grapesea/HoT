"""vote 插件测试：路径级合并与来源级投票两种语义。"""
import unittest

from harness.contracts import Path
from harness.plugins.vote import VotePlugin


def _paths(answers, prefix="p"):
    return [Path(f"{prefix}{i}", reasoning="x", answer=a, prompt_id="t")
            for i, a in enumerate(answers)]


class VotePathMode(unittest.TestCase):
    def test_merges_all_paths_and_counts(self):
        plugin = VotePlugin({"from": ["a", "b"]})
        all_paths = {"a": _paths(["D"] * 10, "a"), "b": _paths(["B"], "b")}
        outcome = plugin.run(None, {"stage_id": "merge", "all_paths": all_paths}, None)
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.answer, "D")      # 10 票压倒 1 票
        self.assertEqual(len(outcome.paths), 11)

    def test_weights_duplicate_paths(self):
        plugin = VotePlugin({"from": ["a", "b"], "weights": {"a": 3}})
        all_paths = {"a": _paths(["B"], "a"), "b": _paths(["D"] * 2, "b")}
        outcome = plugin.run(None, {"stage_id": "merge", "all_paths": all_paths}, None)
        self.assertEqual(outcome.answer, "B")      # 3 票 vs 2 票


class VoteSourceMode(unittest.TestCase):
    def test_each_source_casts_one_vote(self):
        """来源模式下，路径多的一方不会自动压倒路径少的一方。"""
        plugin = VotePlugin({"from": ["a", "b"], "mode": "source"})
        all_paths = {"a": _paths(["D"] * 40, "a"), "b": _paths(["B"], "b")}
        outcome = plugin.run(None, {"stage_id": "merge", "all_paths": all_paths}, None)
        self.assertIsNone(outcome.answer)          # 1:1 平票 → 弃权
        self.assertTrue(outcome.confidence["tie"])

    def test_source_weights_break_ties(self):
        plugin = VotePlugin({"from": ["a", "b"], "mode": "source",
                             "weights": {"a": 10, "b": 2}})
        all_paths = {"a": _paths(["D"] * 40, "a"), "b": _paths(["B"], "b")}
        outcome = plugin.run(None, {"stage_id": "merge", "all_paths": all_paths}, None)
        self.assertEqual(outcome.answer, "D")

    def test_missing_source_is_reported(self):
        plugin = VotePlugin({"from": ["a", "b"], "mode": "source"})
        outcome = plugin.run(None, {"stage_id": "merge", "all_paths": {"a": _paths(["D"])}}, None)
        self.assertEqual(outcome.answer, "D")
        self.assertEqual(outcome.extra["missing_stages"], ["b"])

    def test_all_missing_gives_no_valid_path(self):
        plugin = VotePlugin({"from": ["a"]})
        outcome = plugin.run(None, {"stage_id": "merge", "all_paths": {}}, None)
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.status, "no_valid_path")

    def test_bad_mode_rejected(self):
        with self.assertRaises(ValueError):
            VotePlugin({"from": ["a"], "mode": "nope"})


if __name__ == "__main__":
    unittest.main()