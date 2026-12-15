"""Statistics script checks on CONSTRUCTED ratings (test data only, never results)."""

import unittest

from probes import questionnaire_stats as Q


class QuestionnaireTest(unittest.TestCase):
    def test_chi2_and_binomial(self):
        self.assertAlmostEqual(Q.chi2_sf(3.841, 1), 0.05, places=3)
        self.assertAlmostEqual(Q.chi2_sf(7.815, 3), 0.05, places=3)
        self.assertAlmostEqual(Q.binom_two_sided(0, 5), 0.0625, places=4)

    def test_friedman_perfect_agreement(self):
        rows = [{"rater": f"r{i}", "video": v, "rank": k, "overall": 5 - k, "fidelity": None, "quality": None, "coherence": None}
                for i in range(6) for k, v in enumerate(["A", "B", "C"], 1)]
        fr = Q.friedman(rows)
        self.assertEqual(fr["kendall_W"], 1.0)
        self.assertLess(fr["p"], 0.01)
        pw = Q.pairwise(rows)
        self.assertEqual(pw[0]["a_better"] + pw[0]["b_better"], 6)

    def test_missing_cells_not_imputed(self):
        rows = [{"rater": "r1", "video": "A", "rank": None, "overall": None, "fidelity": 3, "quality": None, "coherence": None}]
        s = Q.summarize(rows)
        self.assertEqual(s["per_video"]["A"]["overall"]["n"], 0)
        self.assertEqual(s["per_video"]["A"]["fidelity"]["mean"], 3)


if __name__ == "__main__":
    unittest.main()
