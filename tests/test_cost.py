"""Cost accounting parses Slurm log names and smoke step times correctly; running jobs are never 'wasted'."""
import unittest
from pathlib import Path

import analyze_cost as ac


class CostTest(unittest.TestCase):
    def test_log_jobid(self):
        self.assertEqual(ac.log_jobid(Path("RL_confirm_16069892_11.out")), "16069892_11")
        self.assertIsNone(ac.log_jobid(Path("RL_confirm_16069524_4294967294.out")))
        self.assertIsNone(ac.log_jobid(Path("notes.out")))

    def test_running_is_not_wasted(self):
        self.assertNotIn("RUNNING", ac.WASTED)
        self.assertNotIn("PENDING", ac.WASTED)
        self.assertIn("CANCELLED", ac.WASTED)

    def test_smoke_parse(self):
        d = ac.ROOT / "artifacts/cost/_test"
        d.mkdir(parents=True, exist_ok=True)
        f = d / "smoke.out"
        f.write_text("1/2 [00:32<00:32, 32.56s/it]\r2/2 [01:18<00:00, 40.38s/it]\n2/2 [01:20<00:00, 40.11s/it]\n")
        try:
            self.assertEqual(ac.smoke_sec_per_step(f), 40.11)
        finally:
            f.unlink()
            d.rmdir()


if __name__ == "__main__":
    unittest.main()
