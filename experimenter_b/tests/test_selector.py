import copy
import json
import random
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from m2a_b import selector as S  # noqa: E402

EXAMPLE = HERE.parent / "examples" / "pool_constructed_3x2.json"


def make_pool(n, k, rng, lam=1.0, chained=False, fact_rate=0.0, grid=None):
    """Random pool. grid=10 draws scores from {0,0.1,...,1} to force many ties."""
    def draw():
        return rng.randint(0, grid) / grid if grid else round(rng.random(), 6)
    positions, edges = [], []
    for i in range(1, n + 1):
        cands = []
        for j in range(k):
            c = {"id": f"p{i}_{j}", "q": draw(), "fact_fail": rng.random() < fact_rate}
            if chained and i > 1:
                # each candidate continues 1..k random predecessors
                preds = rng.sample([f"p{i-1}_{x}" for x in range(k)], rng.randint(1, k))
                c["conditioned_on"] = preds
            cands.append(c)
        positions.append({"position": i, "candidates": cands})
    for i in range(1, n):
        for a in positions[i - 1]["candidates"]:
            for b in positions[i]["candidates"]:
                if b.get("conditioned_on") is None or a["id"] in b["conditioned_on"]:
                    edges.append({"from": a["id"], "to": b["id"], "e": draw()})
    return {"kind": "CONSTRUCTED_TEST_DATA_NOT_RESULT", "pool_id": "rand",
            "objective": {"lambda": lam}, "positions": positions, "edges": edges}


class TestHandoffExample(unittest.TestCase):
    def test_greedy_misses_globally_better_path(self):
        r = S.run(S.load_pool(EXAMPLE))
        st = r["strategies"]
        self.assertEqual(r["status"], "OK")
        self.assertEqual(st["independent"]["path"], ["p1_A", "p2_B", "p3_A"])
        self.assertEqual(st["greedy"]["path"], ["p1_A", "p2_B", "p3_B"])
        self.assertEqual(st["dp"]["path"], ["p1_B", "p2_A", "p3_A"])
        self.assertTrue(r["dp_matches_brute_force"])
        self.assertEqual(r["combinations_total"], 8)
        self.assertEqual(st["dp"]["rank_among_legal"], 1)
        self.assertGreater(st["greedy"]["gap_to_dp"], 0)
        # 6 node units; greedy only scores edges from its own pick, dp scores all 8
        self.assertEqual(st["greedy"]["review_units"], {"node_units": 6, "edge_units": 4})
        self.assertEqual(st["dp"]["review_units"], {"node_units": 6, "edge_units": 8})

    def test_fact_constraint_removes_candidate(self):
        r = S.run(S.load_pool(EXAMPLE), apply_fact_constraints=True)
        self.assertEqual(r["eligible_per_position"], [2, 1, 2])
        self.assertIn("position 2: only one eligible candidate, no selection room there", r["notes"])
        for name in ("independent", "greedy", "dp"):
            self.assertNotIn("p2_B", r["strategies"][name]["path"])

    def test_reference_path_scored_on_same_objective(self):
        r = S.run(S.load_pool(EXAMPLE), reference_paths={"upstream": ["p1_A", "p2_A", "p3_A"]})
        ref = r["reference_paths"]["upstream"]
        self.assertTrue(ref["legal"])
        self.assertAlmostEqual(ref["objective"], 0.9 + 0.7 + 0.85 + 0.2 + 0.8)


class TestAgainstBruteForce(unittest.TestCase):
    def test_random_pools(self):
        rng = random.Random(20261211)
        for trial in range(400):
            n, k = rng.randint(1, 5), rng.randint(1, 4)
            pool = make_pool(n, k, rng, lam=rng.choice([0.0, 0.5, 1.0, 2.0]),
                             chained=rng.random() < 0.5, fact_rate=0.2,
                             grid=10 if trial % 2 else None)
            for facts in (False, True):
                r = S.run(S.load_pool(pool), apply_fact_constraints=facts)
                if r["status"] != "OK":
                    continue
                self.assertTrue(r["dp_matches_brute_force"], (trial, facts))
                dp = r["strategies"]["dp"]["objective"]
                for name in ("independent", "greedy"):
                    o = r["strategies"][name].get("objective")
                    if o is not None:
                        self.assertLessEqual(o, dp + 1e-9)

    def test_dp_is_deterministic_under_ties(self):
        rng = random.Random(7)
        pool = make_pool(4, 3, rng, grid=1)  # scores only 0 or 1: many ties
        first = S.run(S.load_pool(pool))["strategies"]["dp"]["path"]
        for _ in range(5):
            self.assertEqual(S.run(S.load_pool(copy.deepcopy(pool)))["strategies"]["dp"]["path"], first)


class TestLegalityAndErrors(unittest.TestCase):
    def base(self):
        return json.loads(EXAMPLE.read_text(encoding="utf-8"))

    def test_conditioned_on_restricts_paths(self):
        pool = self.base()
        # p2_A was generated from p1_A's last frame: p1_B -> p2_A is not a legal combination
        pool["positions"][1]["candidates"][0]["conditioned_on"] = ["p1_A"]
        r = S.run(S.load_pool(pool))
        self.assertEqual(r["combinations_legal"], 6)
        dp = r["strategies"]["dp"]["path"]
        self.assertFalse(dp[0] == "p1_B" and dp[1] == "p2_A")
        # independent choice ignores dependencies and may produce an illegal path
        ev = S.evaluate_path(S.load_pool(pool), ["p1_B", "p2_A", "p3_A"])
        self.assertFalse(ev["legal"])

    def test_no_feasible_path(self):
        pool = self.base()
        for c in pool["positions"][1]["candidates"]:
            c["fact_fail"] = True
        r = S.run(S.load_pool(pool), apply_fact_constraints=True)
        self.assertEqual(r["status"], "NO_FEASIBLE_PATH")

    def test_greedy_dead_end_reported(self):
        pool = self.base()
        pool["positions"][1]["candidates"][0]["conditioned_on"] = ["p1_B"]
        pool["positions"][1]["candidates"][1]["conditioned_on"] = ["p1_B"]
        pool["edges"] = [e for e in pool["edges"] if e["from"] != "p1_A"]
        r = S.run(S.load_pool(pool))
        self.assertIsNone(r["strategies"]["greedy"]["path"])
        self.assertEqual(r["strategies"]["greedy"]["review_units"]["dead_end_at_position"], 2)
        self.assertEqual(r["strategies"]["dp"]["path"][0], "p1_B")

    def test_missing_scores_are_errors(self):
        pool = self.base()
        del pool["positions"][0]["candidates"][0]["q"]
        with self.assertRaises(S.PoolError):
            S.load_pool(pool)
        pool = self.base()
        pool["edges"] = pool["edges"][1:]
        with self.assertRaises(S.PoolError):
            S.run(S.load_pool(pool))

    def test_bad_structure(self):
        pool = self.base()
        pool["edges"].append({"from": "p1_A", "to": "p3_A", "e": 1})
        with self.assertRaises(S.PoolError):
            S.load_pool(pool)
        pool = self.base()
        pool["kind"] = None
        with self.assertRaises(S.PoolError):
            S.load_pool(pool)


class TestUnifiedQualification(unittest.TestCase):
    """R06.1: pending candidates / seams and thresholds are applied like in scoring.select."""

    def pool(self):
        third = lambda n: f"{n}/9"
        return {"kind": "CONSTRUCTED_TEST_DATA_NOT_RESULT", "objective": {"lambda": 1, "q_min": 0.5, "e_min": 0.5},
                "positions": [
                    {"position": 1, "candidates": [{"id": "a1", "q": 0.8889, "q_exact": third(8)},
                                                   {"id": "a2", "q": 0.8889, "q_exact": third(8)}]},
                    {"position": 2, "candidates": [{"id": "b1", "q": 1.0, "pending": True},
                                                   {"id": "b2", "q": 0.7778, "q_exact": third(7)},
                                                   {"id": "b3", "q": 0.4}]}],
                "edges": [{"from": a, "to": b, "e": 0.9, "e_exact": "9/10"} for a in ("a1", "a2") for b in ("b1", "b2", "b3")]}

    def test_pending_and_low_q_excluded_exact_tie_by_index(self):
        pool = self.pool()
        pool["edges"][1]["e"] = 0.3                     # a1->b2 below e_min: blocked step
        pool["edges"][1]["e_exact"] = "3/10"
        rep = S.run(S.load_pool(pool), apply_fact_constraints=True)
        self.assertEqual(rep["strategies"]["dp"]["path"], ["a2", "b2"])
        self.assertTrue(rep["dp_matches_brute_force"])
        self.assertTrue(rep["strategies"]["dp"]["qualified"])
        # independent ignores seams: it may pick a blocked step, and that is reported
        self.assertEqual(rep["strategies"]["independent"]["path"], ["a1", "b2"])
        self.assertFalse(rep["strategies"]["independent"]["qualified"])

    def test_exact_values_make_true_ties(self):
        rep = S.run(S.load_pool(self.pool()), apply_fact_constraints=True)
        self.assertEqual(rep["strategies"]["dp"]["path"], ["a1", "b2"])     # a1 and a2 exactly tied -> index order
        self.assertEqual(rep["top_paths"][0]["objective"], rep["top_paths"][1]["objective"])

    def test_pending_seam_blocks_step(self):
        pool = self.pool()
        for e in pool["edges"]:
            if e["to"] == "b2":
                e["pending"] = True
        rep = S.run(S.load_pool(pool), apply_fact_constraints=True)
        self.assertEqual(rep["status"], "NO_FEASIBLE_PATH")


if __name__ == "__main__":
    unittest.main()
