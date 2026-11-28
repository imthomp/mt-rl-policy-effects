"""Pooled human evaluation clusters by shared English source (results/recipe_human_eval_amendment_1.json)."""
import unittest

import numpy as np

from analyze_recipe_human_eval import bootstrap_difference, pooled_source_bootstrap


def rows(n_sources: int = 40, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [{"segment_key": f"doc{i:03d}|0|0", "difference": float(rng.normal(2.0, 10.0))} for i in range(n_sources)]


class PooledHumanTests(unittest.TestCase):
    def test_identical_second_language_does_not_narrow_interval(self):
        spanish = rows()
        chinese = [dict(r) for r in spanish]  # same sources, same differences
        alone = pooled_source_bootstrap(spanish, 4000, 7)
        pooled = pooled_source_bootstrap(spanish + chinese, 4000, 7)
        np.testing.assert_allclose(alone["ci95"], pooled["ci95"], atol=1e-9)
        self.assertEqual(pooled["n_sources"], 40)
        self.assertEqual(pooled["n_language_observations"], 80)

    def test_row_bootstrap_would_have_narrowed_it(self):
        spanish = rows()
        doubled = spanish + [dict(r) for r in spanish]
        row = bootstrap_difference(doubled, 4000, 7)["ci95"]
        cluster = pooled_source_bootstrap(doubled, 4000, 7)["ci95"]
        self.assertLess(row[1] - row[0], cluster[1] - cluster[0])

    def test_single_language_matches_per_language_bootstrap_scale(self):
        spanish = rows()
        a = pooled_source_bootstrap(spanish, 4000, 7)
        b = bootstrap_difference(spanish, 4000, 7)
        self.assertAlmostEqual(a["mean_difference"], b["mean_difference"])
        np.testing.assert_allclose(a["ci95"], b["ci95"], atol=1e-9)  # same draws, one row per source


if __name__ == "__main__":
    unittest.main()
