"""Clustered recipe bootstrap (results/recipe_analysis_amendment_1.json)."""
import unittest

import numpy as np

from analyze_grpo_recipe import CHRF, OUTPUT_NAMES, clustered_bootstrap, document_of, paired_bootstrap


def synthetic_items(n_docs: int = 30, per_doc: int = 3, seed: int = 0) -> list[dict]:
    """Segments share a document effect, as real documents do (topic, register, difficulty)."""
    rng = np.random.default_rng(seed)
    words = ["der", "die", "das", "Haus", "Katze", "läuft", "schnell", "heute", "nicht", "gut"]
    items = []
    for d in range(n_docs):
        effect = float(rng.normal(0.0, 0.15))
        for k in range(per_doc):
            def sentence():
                return " ".join(rng.choice(words, size=6))
            outputs = {name: sentence() for name in OUTPUT_NAMES}
            items.append({"document": f"doc{d}", "segment": f"doc{d}|0|{k}", "reference": sentence(),
                          "outputs": outputs,
                          "comet22": {name: float(rng.normal(0.7, 0.05))
                                      + (effect if name == "condition_final" else 0.0)
                                      for name in OUTPUT_NAMES}})
    return items


class ClusterBootstrapTests(unittest.TestCase):
    def test_document_is_first_key_field(self):
        self.assertEqual(document_of("test-en-news_x|3|795"), "test-en-news_x")

    def test_summed_statistics_equal_corpus_chrf(self):
        items = synthetic_items()
        refs = [[x["reference"] for x in items]]
        hyps = [x["outputs"]["condition_final"] for x in items]
        stats = np.array(CHRF._extract_corpus_statistics(hyps, refs)).sum(axis=0)
        self.assertAlmostEqual(CHRF._compute_score_from_stats(list(stats)).score,
                               CHRF.corpus_score(hyps, refs).score, places=10)

    def test_point_estimates_match_direct_computation(self):
        items = synthetic_items()
        result = paired_bootstrap(items)
        refs = [[x["reference"] for x in items]]
        chrf = {name: CHRF.corpus_score([x["outputs"][name] for x in items], refs).score
                for name in OUTPUT_NAMES}
        expected = ((chrf["condition_final"] - chrf["condition_initial"])
                    - (chrf["baseline_final"] - chrf["baseline_initial"]))
        self.assertAlmostEqual(result["chrf_change_contrast"], expected, places=8)
        self.assertEqual(result["n_document_clusters"], 30)
        self.assertEqual(result["n_paired_seed_segments"], 90)

    def test_duplicated_seed_does_not_narrow_interval(self):
        items = synthetic_items()
        duplicated = items + [{**x, "seed": 1} for x in items]  # a second seed identical to the first
        once, twice = paired_bootstrap(items), paired_bootstrap(duplicated)
        for field in ("comet22_change_contrast_ci95", "chrf_change_contrast_ci95"):
            np.testing.assert_allclose(once[field], twice[field], rtol=0, atol=1e-9)
        self.assertEqual(twice["n_paired_seed_segments"], 2 * once["n_paired_seed_segments"])

    def test_row_bootstrap_would_have_narrowed_it(self):
        """The frozen (seed, segment) unit narrows the interval on the same duplicated data."""
        items = synthetic_items()
        duplicated = items + items
        diffs = np.array([(x["comet22"]["condition_final"] - x["comet22"]["condition_initial"])
                          - (x["comet22"]["baseline_final"] - x["comet22"]["baseline_initial"])
                          for x in duplicated])
        rng = np.random.default_rng(20261125)
        boot = diffs[rng.integers(0, len(diffs), size=(2000, len(diffs)))].mean(axis=1)
        row_width = np.quantile(boot, 0.975) - np.quantile(boot, 0.025)
        cluster = paired_bootstrap(duplicated)["comet22_change_contrast_ci95"]
        self.assertLess(row_width, cluster[1] - cluster[0])

    def test_cluster_draws_keep_documents_whole(self):
        diffs = np.array([1.0, 1.0, -1.0])
        stats = {name: np.ones((3, 18)) for name in OUTPUT_NAMES}
        result = clustered_bootstrap(diffs, stats, ["a", "a", "b"], samples=500, seed=1)
        # Only three resample means are possible: all a (1.0), all b (-1.0), or one of each (1/3).
        self.assertEqual(result["n_document_clusters"], 2)
        self.assertGreaterEqual(result["comet22_change_contrast_ci95"][0], -1.0)
        self.assertLessEqual(result["comet22_change_contrast_ci95"][1], 1.0)


if __name__ == "__main__":
    unittest.main()
