"""M0 验收测试：回放存档，必须复现三个模块自己公布的数字。

这些数字来自各自的 README / summary.json，是回归基线：
  greedy 198/254 (77.95%)、SC@10 218 (85.83%)、SC@40 222 (87.40%)、
  IRCoT nor_qa 212 (83.46%)、debate@1024 207 (81.50%)、debate@2048 211 (83.07%)。
"""
import unittest

from harness import datasets
from harness.policy import Policy
from harness.runner import run_dataset

from .support import run_tmp


class BaselineReproduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = datasets.aqua.load_repo("test")

    def _run(self, config: str) -> dict:
        policy = Policy.load(f"harness/configs/{config}")
        with run_tmp() as tmp:
            return run_dataset(policy, self.questions, tmp, verbose=False)

    def test_dataset_alignment(self):
        """行号必须与 SC 存档的 index 对齐（存档里 index=163 的答案是 D）。"""
        self.assertEqual(len(self.questions), 254)
        self.assertEqual(self.questions[163].gold, "D")
        self.assertIn(self.questions[0].gold, self.questions[0].letters)
        self.assertEqual(sorted(self.questions[0].options), list("ABCDE"))

    def test_greedy(self):
        summary = self._run("p0_greedy.json")
        self.assertEqual(summary["correct"], 198)

    def test_sc10(self):
        summary = self._run("p1_sc10.json")
        self.assertEqual(summary["correct"], 218)

    def test_sc40(self):
        summary = self._run("p1_sc40.json")
        self.assertEqual(summary["correct"], 222)

    def test_ircot_aqua(self):
        summary = self._run("p6_ircot.json")
        self.assertEqual(summary["correct"], 212)

    def test_sc_ircot_ensemble(self):
        """SC@10 + IRCoT 两条异质来源合并计票。"""
        summary = self._run("p10_sc_ircot_ensemble.json")
        self.assertEqual(summary["correct"], 220)

    def test_hero_ensemble(self):
        """SC@40 锚 + IRCoT + 辩论，来源级加权投票。"""
        summary = self._run("p12_hetero_ensemble.json")
        self.assertEqual(summary["correct"], 223)

    def test_escalate_ircot(self):
        summary = self._run("p11_escalate_ircot.json")
        self.assertEqual(summary["correct"], 219)

    def test_debate_1024(self):
        summary = self._run("p4_debate_1024.json")
        self.assertEqual(summary["correct"], 207)

    def test_debate_2048(self):
        summary = self._run("p4_debate_2048.json")
        self.assertEqual(summary["correct"], 211)

    def test_debate_token_accounting(self):
        """成本统计必须与 debate 模块自己的 summary.json 对得上（含全部轮次）。"""
        self.assertEqual(self._run("p4_debate_1024.json")["tokens"]["total"], 1_079_419)
        self.assertEqual(self._run("p4_debate_2048.json")["tokens"]["total"], 1_132_501)


if __name__ == "__main__":
    unittest.main()
