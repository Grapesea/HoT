import unittest

from harness.policy import Policy, Step, gate_ok


class TestGates(unittest.TestCase):
    def test_threshold_pass(self):
        self.assertTrue(gate_ok({"top1_share_lt": 0.9}, {"top1_share": 0.6}))

    def test_threshold_fail(self):
        self.assertFalse(gate_ok({"top1_share_lt": 0.9}, {"top1_share": 0.95}))

    def test_missing_metric_is_false(self):
        """指标缺失时必须保守：不升级、不提前收敛。"""
        self.assertFalse(gate_ok({"margin_gte": 0.5}, {"top1_share": 0.9}))

    def test_none_spec_always_true(self):
        self.assertTrue(gate_ok(None, {}))

    def test_bad_suffix(self):
        with self.assertRaises(ValueError):
            gate_ok({"margin": 0.5}, {"margin": 0.5})


class TestPolicyLoading(unittest.TestCase):
    def test_cascade_loads(self):
        policy = Policy.load("harness/configs/p3_cascade.json")
        self.assertEqual([step.id for step in policy.steps],
                         ["sc10", "verify", "debate", "judge"])
        self.assertIn("accept", policy.gates)

    def test_unknown_gate_is_rejected(self):
        policy = Policy(name="x", steps=[Step(id="a", use="u", when="nope")],
                        sources={"u": {}})
        with self.assertRaises(KeyError):
            policy.validate()


if __name__ == "__main__":
    unittest.main()
