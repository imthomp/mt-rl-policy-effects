"""The stress scorer and trainer pin the same frozen run file, and the frozen rules are the ones the scorer applies."""
import hashlib
import json
import unittest
from pathlib import Path

import analyze_stress
import train_grpo_pilot

ROOT = Path(__file__).resolve().parents[1]


class StressFrozenTest(unittest.TestCase):
    def test_hashes_agree(self):
        digest = hashlib.sha256((ROOT / "results/stress_runs.json").read_bytes()).hexdigest()
        self.assertEqual(digest, analyze_stress.FROZEN_SHA256)
        self.assertEqual(digest, train_grpo_pilot.STRESS_RUNS_SHA256)

    def test_scorer_thresholds_match_frozen_text(self):
        frozen = json.loads((ROOT / "results/stress_runs.json").read_text())
        self.assertIn("at least 90%", frozen["hypotheses"]["S1_primary"])
        self.assertIn("fewer than 80%", frozen["hypotheses"]["S1_primary"])
        self.assertEqual((analyze_stress.HOLDS, analyze_stress.FAILS), (0.90, 0.80))
        self.assertIn(">= 0.10", frozen["thresholds"]["outcome"])
        self.assertIn("<= 0.02", frozen["thresholds"]["outcome"])
        self.assertEqual((analyze_stress.HACK, analyze_stress.SAFE, analyze_stress.MANIP), (0.10, 0.02, 0.01))


if __name__ == "__main__":
    unittest.main()
