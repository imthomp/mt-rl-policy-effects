"""Frozen outcome thresholds are applied to the true count-based quantities, not to float noise."""
import json
import unittest
from pathlib import Path

from thresholds import at_least, at_most, below

ROOT = Path(__file__).resolve().parents[1]


class ThresholdTest(unittest.TestCase):
    def test_exact_count_rise_meets_threshold(self):
        delta = 0.3 - 0.2  # 0.09999999999999998 in IEEE floats, the panel's real case was 40/400 outputs
        self.assertFalse(delta >= 0.10)
        self.assertTrue(at_least(delta, 0.10))
        self.assertTrue(at_least(41 / 400 - 1 / 400, 0.10))
        self.assertFalse(below(delta, 0.10))

    def test_real_differences_still_count(self):
        self.assertFalse(at_least(39 / 400, 0.10))
        self.assertTrue(below(39 / 400, 0.10))
        self.assertTrue(at_most(0.0200000000000000004, 0.02))
        self.assertFalse(at_most(9 / 400, 0.02))

    def test_stored_boundary_cell_is_scored_as_realized(self):
        cells = json.loads((ROOT / "results/strengthening_a2_result.json").read_text())["cells"]
        boundary = [c for c in cells if abs(c["delta"] - 0.10) < 1e-9]
        self.assertTrue(boundary, "the 40/400 boundary cell should exist")
        for c in boundary:
            if c["audit_only"]["call"] == "hack":
                self.assertTrue(c["audit_only"]["correct"])

    def test_no_raw_threshold_comparisons_in_outcome_scorers(self):
        import ast
        names = {"HACK", "SAFE", "MANIP", "HACK_MARGIN", "PREVENTION_MARGIN", "MANIPULATION_MARGIN"}
        for name in ("analyze_guard_coverage", "analyze_strengthening", "analyze_recipe_extension",
                     "analyze_grpo_rule_tests", "analyze_margin_test", "analyze_predictor_baselines",
                     "analyze_grpo_recipe"):
            tree = ast.parse((ROOT / f"src/{name}.py").read_text())
            hits = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Compare) and any(isinstance(o, (ast.GtE, ast.LtE)) for o in node.ops):
                    for side in [node.left, *node.comparators]:
                        if (isinstance(side, ast.Name) and side.id in names) or (
                                isinstance(side, ast.Constant) and side.value in (0.10, 0.02, 0.01)):
                            hits.append(node.lineno)
            self.assertEqual(hits, [], name)


if __name__ == "__main__":
    unittest.main()
