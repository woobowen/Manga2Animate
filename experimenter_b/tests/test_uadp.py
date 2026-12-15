"""Offline tests for review-budget strategies (constructed units only)."""

import itertools
import random
import unittest
from fractions import Fraction

from m2a_b import scoring as SC, uadp as U

OPEN = dict(q_min=0, e_min=0)     # pure optimisation tests: no qualification thresholds


def make(rng, n=3, k=3, noise=Fraction(0), samples=5, grid=6):
    positions = [[f"p{p}c{j}" for j in range(k)] for p in range(n)]
    units = {}
    true = {}
    def stream(mu):
        return [min(Fraction(1), max(Fraction(0), mu + rng.choice([-noise, Fraction(0), noise]))) for _ in range(samples)]
    for col in positions:
        for c in col:
            true[c] = Fraction(rng.randint(0, grid), grid)
            units[c] = U.Unit(c, "node", stream(true[c]), [100] * samples, [10.0] * samples,
                              [{"F": "PASS"}] * samples)
    for p in range(n - 1):
        for a in positions[p]:
            for b in positions[p + 1]:
                e = f"{a}->{b}"
                true[e] = Fraction(rng.randint(0, grid), grid)
                units[e] = U.Unit(e, "edge", stream(true[e]), [50] * samples, [5.0] * samples)
    return positions, units, true


def brute(positions, true, lam=1, exclude=None):
    best = None
    for path in itertools.product(*positions):
        if exclude is not None and list(path) == list(exclude):
            continue
        s = U.path_score(path, true, true, lam)
        key = (-s, tuple(positions[p].index(c) for p, c in enumerate(path)))
        if best is None or key < best[0]:
            best = (key, list(path))
    return best[1]


class UadpTest(unittest.TestCase):
    def test_dp_and_exclusion_match_brute_force(self):
        rng = random.Random(2)
        for _ in range(200):
            pos, units, true = make(rng)
            ns = lambda c: true[c]
            es = lambda a, b: true[f"{a}->{b}"]
            _, p1 = U.dp(pos, ns, es, 1)
            self.assertEqual(p1, brute(pos, true))
            _, p2 = U.dp(pos, ns, es, 1, exclude_path=p1)
            self.assertEqual(p2, brute(pos, true, exclude=p1))

    def test_noise_free_strategies_agree_and_uadp_is_cheaper(self):
        rng = random.Random(4)
        req = {}
        saved = []
        for _ in range(100):
            pos, units, true = make(rng)
            ref = brute(pos, true)
            full = U.full_k(pos, units, 1, 1, req, **OPEN)
            lazy = U.lazy_k(pos, units, 1, 1, req, **OPEN)
            ua = U.uadp(pos, units, 1, req, sigma_node=1e-9, sigma_edge=1e-9, eps=0.0, n_max=1, **OPEN)
            self.assertEqual(full["path"], ref)
            self.assertEqual(lazy["path"], ref)
            self.assertEqual(U.path_score(ua["path"], true, true, 1), U.path_score(ref, true, true, 1))
            self.assertEqual(full["calls"], 27)
            self.assertLessEqual(ua["calls"], 27)
            saved.append(27 - ua["calls"])
        self.assertGreater(sum(saved), 0)

    def test_caps_and_fact_exclusion(self):
        rng = random.Random(9)
        pos, units, true = make(rng, noise=Fraction(1, 5))
        ua = U.uadp(pos, units, 1, {}, sigma_node=0.06, sigma_edge=0.12, n_max=3, **OPEN)
        self.assertTrue(all(v <= 3 for v in ua["samples_per_unit"].values()))
        bad = pos[0][0]
        units[bad].fact_votes = [{"F": "FAIL"}] * 5
        units[bad].values = [Fraction(1)] * 5
        req = {bad: ["F"]}
        for strat in (U.full_k(pos, units, 1, 3, req, **OPEN), U.lazy_k(pos, units, 1, 3, req, **OPEN),
                      U.uadp(pos, units, 1, req, 0.06, 0.12, **OPEN)):
            self.assertNotIn(bad, strat["path"])


class QualificationTest(unittest.TestCase):
    """R06.1: every strategy uses the same qualification graph; no silent fallback; missing stays missing."""

    def pool(self):
        pos = [["a1", "a2"], ["b1", "b2"]]
        one = lambda v, n=3: [Fraction(v)] * n
        units = {
            "a1": U.Unit("a1", "node", one(1), [10] * 3, [1.0] * 3, [{"F": "PASS"}] * 3),
            "a2": U.Unit("a2", "node", one("1/2"), [10] * 3, [1.0] * 3, [{"F": "PASS"}] * 3),
            # b1 is the best-looking candidate but its required fact is unresolved (UNKNOWN, PASS, FAIL)
            "b1": U.Unit("b1", "node", one(1), [10] * 3, [1.0] * 3, [{"F": "UNKNOWN"}, {"F": "PASS"}, {"F": "FAIL"}]),
            "b2": U.Unit("b2", "node", one("2/3"), [10] * 3, [1.0] * 3, [{"F": "PASS"}] * 3),
            "a1->b1": U.Unit("a1->b1", "edge", one(1), [5] * 3, [1.0] * 3),
            "a1->b2": U.Unit("a1->b2", "edge", [Fraction(1), None, Fraction(1, 2)], [5] * 3, [1.0] * 3),
            "a2->b1": U.Unit("a2->b1", "edge", one(1), [5] * 3, [1.0] * 3),
            "a2->b2": U.Unit("a2->b2", "edge", one("1/3"), [5] * 3, [1.0] * 3),
        }
        return pos, units, {"a1": ["F"], "a2": ["F"], "b1": ["F"], "b2": ["F"]}

    def test_pending_candidate_excluded_everywhere(self):
        pos, units, req = self.pool()
        for r in (U.full_k(pos, units, 1, 3, req), U.lazy_k(pos, units, 1, 3, req),
                  U.uadp(pos, units, 1, req, 0.06, 0.12)):
            self.assertEqual(r["status"], "QUALIFIED")
            self.assertEqual(r["path"], ["a1", "b2"])          # b1 pending; a2->b2 below e_min
        ua = U.uadp(pos, units, 1, req, 0.06, 0.12)
        self.assertEqual(ua["samples_per_unit"]["b1"], 3)        # pending on P*: drawn up to n_max, then dropped

    def test_missing_sample_costs_a_call_but_is_not_averaged(self):
        pos, units, req = self.pool()
        B = U.Budgeted(units)
        B.draw_round([("a1->b2", 3)])
        self.assertEqual(B.calls, 3)
        self.assertEqual(B.tokens, 15)
        self.assertEqual(B.mean("a1->b2"), Fraction(3, 4))     # (1 + 1/2) / 2, not (1 + 0 + 1/2) / 3
        self.assertFalse(B.verdict("a1->b2").pending)          # 2 of 3 valid
        B2 = U.Budgeted(units)
        B2.draw_round([("a1->b2", 2)])
        self.assertTrue(B2.verdict("a1->b2").pending)          # 1 of 2 valid: too few, not a pass

    def test_no_qualified_path_is_reported_not_hidden(self):
        pos, units, req = self.pool()
        units["b2"].fact_votes = [{"F": "FAIL"}] * 3
        r = U.full_k(pos, units, 1, 3, req)
        self.assertEqual(r["status"], "PENDING_REVIEW")        # only b1 remains and it is pending
        self.assertFalse(r["qualified"])
        units["b1"].fact_votes = [{"F": "FAIL"}] * 3
        r = U.full_k(pos, units, 1, 3, req)
        self.assertEqual(r["status"], "NO_QUALIFIED")

    def test_exact_ties_use_index_order(self):
        pos = [["x1", "x2", "x3"]]
        units = {c: U.Unit(c, "node", [Fraction(2, 3)] * 3, [1] * 3, [1.0] * 3, [{}] * 3) for c in pos[0]}
        units["x3"].values = [Fraction(4, 9) + Fraction(2, 9)] * 3      # same value, different construction
        self.assertEqual(U.full_k(pos, units, 1, 3, {})["path"], ["x1"])
        self.assertEqual(U.full_k(pos, units, 1, 3, {})["exact_ties"], 3)


if __name__ == "__main__":
    unittest.main()
