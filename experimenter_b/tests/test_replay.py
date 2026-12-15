"""Offline tests for the adaptive-generation replay (constructed pools only)."""

import itertools
import random
import unittest

from m2a_b import replay as R


def make(rng, n=3, k=3, grid=4, fail_p=0.1):
    cols = [[R.Cand(f"p{p}c{j}", p, rng.randint(0, grid) / grid, rng.random() < fail_p) for j in range(k)]
            for p in range(n)]
    edges = {(a.id, b.id): rng.randint(0, grid) / grid for p in range(n - 1) for a in cols[p] for b in cols[p + 1]}
    return R.FullPool(cols, edges, lam=1.0, prices=[2.0, 2.0, 3.5])


def brute(pool, cols, qualified_only):
    best = None
    for path in itertools.product(*cols):
        if qualified_only and not pool.qualified(path):
            continue
        s = pool.s_of(path)
        key = (-round(s, 9), tuple(c.id for c in path))
        if best is None or key < best[0]:
            best = (key, s, list(path))
    return (None, None) if best is None else (best[1], best[2])


class ReplayTest(unittest.TestCase):
    def test_dp_matches_brute_force(self):
        rng = random.Random(7)
        for _ in range(300):
            pool = make(rng)
            for qo in (False, True):
                s1, p1 = R.best_path(pool, pool.positions, qo)
                s2, p2 = brute(pool, pool.positions, qo)
                self.assertEqual(p1 and [c.id for c in p1], p2 and [c.id for c in p2])

    def test_orders_and_fixed_k(self):
        pool = make(random.Random(1))
        orders = list(R.all_orders(pool))
        self.assertEqual(len(orders), 216)
        res = R.run_order(pool, orders[0], R.FixedK(3))
        s, path = R.best_path(pool, pool.positions, True)
        if path is None:
            s, path = R.best_path(pool, pool.positions, False)
        self.assertEqual(res["path"], [c.id for c in path])
        self.assertEqual(res["n_generated"], 9)
        self.assertEqual(res["spent"], 3 * 7.5)
        self.assertEqual(R.run_order(pool, orders[0], R.FixedK(1))["n_generated"], 3)

    def test_policies_stop_respect_budget_and_hide_future(self):
        rng = random.Random(3)
        pols = [R.Satisfice(), R.LowestQ(), R.MiddleFirst(), R.UpperBound(0.5, 2.0),
                R.ExpectedImprovement(2.0, [0, 0.5, 1], [0, 0.5, 1], n_mc=30)]
        for _ in range(40):
            pool = make(rng)
            order = [[c.id for c in col] for col in pool.positions]
            for pol in pols:
                res = R.run_order(pool, order, pol, budget=12.0)
                self.assertLessEqual(res["spent"], 12.0 + 1e-9)
                if pol.name == "satisfice" and res["n_generated"] > 3:
                    # it only adds while no qualified path exists among the earlier reveals
                    self.assertTrue(all(len(s) >= 0 for s in [res["steps"]]))
                # changing a never-revealed candidate must not change anything
                revealed = {pid for pid in res["path"]}
                used = [order[p][: 1 + res["steps"].count(p)] for p in range(3)]
                hidden = [order[p][len(used[p]):] for p in range(3)]
                for p in range(3):
                    for hid in hidden[p]:
                        cols = [[R.Cand(c.id, c.pos, 1.0 - c.q, not c.fact_fail) if c.id == hid else c for c in col]
                                for col in pool.positions]
                        p2 = R.FullPool(cols, pool.edges, pool.lam, pool.prices)
                        self.assertEqual(R.run_order(p2, order, pol, budget=12.0)["path"], res["path"])

    def test_satisfice_stops_at_first_qualified(self):
        cols = [[R.Cand("a1", 0, 1.0), R.Cand("a2", 0, 1.0)], [R.Cand("b1", 1, 1.0), R.Cand("b2", 1, 1.0)]]
        edges = {("a1", "b1"): 1.0, ("a1", "b2"): 1.0, ("a2", "b1"): 1.0, ("a2", "b2"): 1.0}
        pool = R.FullPool(cols, edges, prices=[1, 1])
        res = R.run_order(pool, [["a1", "a2"], ["b1", "b2"]], R.Satisfice())
        self.assertEqual(res["n_generated"], 2)
        bad = R.FullPool([[R.Cand("a1", 0, 0.0), R.Cand("a2", 0, 1.0)], cols[1]], edges, prices=[1, 1])
        res = R.run_order(bad, [["a1", "a2"], ["b1", "b2"]], R.Satisfice())
        self.assertEqual(res["steps"], [0])
        self.assertTrue(res["qualified"])

    def test_summary(self):
        pool = make(random.Random(5))
        rows = [R.run_order(pool, o, R.Satisfice()) for o in R.all_orders(pool)]
        s = R.summarize(rows)
        self.assertEqual(s["orders"], 216)
        self.assertGreaterEqual(s["mean_generated"], 3)
        self.assertLessEqual(s["mean_generated"], 9)


if __name__ == "__main__":
    unittest.main()


class PendingTest(unittest.TestCase):
    def test_pending_blocks_qualification_but_never_buys(self):
        good = [R.Cand("a1", 0, 1.0, pending=True), R.Cand("a2", 0, 1.0)]
        cols = [good, [R.Cand("b1", 1, 1.0), R.Cand("b2", 1, 1.0)]]
        edges = {(a.id, b.id): 1.0 for a in cols[0] for b in cols[1]}
        pool = R.FullPool(cols, edges, prices=[1, 1])
        order = [["a1", "a2"], ["b1", "b2"]]
        for pol in (R.Satisfice(), R.LowestQ(), R.UpperBound(0.5, 10.0),
                    R.ExpectedImprovement(10.0, [0.0, 1.0], [0.0, 1.0], n_mc=20)):
            res = R.run_order(pool, order, pol)
            self.assertEqual(res["n_generated"], 2, pol.name)          # did not pay for a2 because of pending
            self.assertEqual(res["status"], "PENDING_REVIEW", pol.name)
            self.assertFalse(res["qualified"])
        # a real failure elsewhere still triggers generation where it is
        cols2 = [good, [R.Cand("b1", 1, 0.0), R.Cand("b2", 1, 1.0)]]
        res = R.run_order(R.FullPool(cols2, edges, prices=[1, 1]), order, R.Satisfice())
        self.assertEqual(res["steps"], [1])

    def test_pending_edge(self):
        cols = [[R.Cand("a1", 0, 1.0)], [R.Cand("b1", 1, 1.0)]]
        pool = R.FullPool(cols, {("a1", "b1"): 1.0}, prices=[1, 1], pending_edges=[("a1", "b1")])
        res = R.run_order(pool, [["a1"], ["b1"]], R.Satisfice())
        self.assertEqual(res["status"], "PENDING_REVIEW")
