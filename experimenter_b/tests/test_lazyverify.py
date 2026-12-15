"""VRLV correctness on CONSTRUCTED pools (test data only): equals 'review everything, then rank'."""

import itertools
import random
import unittest
from fractions import Fraction

from m2a_b import lazyverify as LV


def pool(rng, n=3, k=3):
    pos = [[f"p{p}c{j}" for j in range(k)] for p in range(n)]
    score = {c: Fraction(rng.randint(0, 6), 6) for col in pos for c in col}     # ties on purpose
    return pos, score


def units_of(pos):
    out = [c for col in pos for c in col]
    out += [LV.edge_key(a, b) for p in range(len(pos) - 1) for a in pos[p] for b in pos[p + 1]]
    return out


def brute(pos, score, ok):
    best = None
    for p in itertools.product(*pos):
        if all(ok(u) for u in LV.path_units(p)):
            key = (-sum(score[c] for c in p), tuple(pos[i].index(c) for i, c in enumerate(p)))
            if best is None or key < best[0]:
                best = (key, list(p))
    return best[1] if best else None


class LazyVerifyTest(unittest.TestCase):
    def test_equals_full_review_on_random_pools(self):
        rng = random.Random(7)
        for prob in (0.0, 0.2, 0.5, 0.8, 1.0):
            for _ in range(300):
                n, k = rng.randint(1, 4), rng.randint(1, 4)
                pos, score = pool(rng, n, k)
                verdict = {u: (LV.PASS if rng.random() >= prob else rng.choice([LV.FAIL, LV.PENDING])) for u in units_of(pos)}
                calls = []

                def verify(us):
                    calls.extend(us)
                    return {u: verdict[u] for u in us}
                out = LV.lazy_verify(pos, score, verify)
                ref = brute(pos, score, lambda u: verdict[u] == LV.PASS)
                self.assertEqual(out.path if out.status == "QUALIFIED" else None, ref)
                self.assertEqual(ref, LV.full_answer(pos, score, lambda u: verdict[u]))
                self.assertEqual(len(calls), len(set(calls)))                 # each unit verified once
                self.assertLessEqual(len(calls), len(units_of(pos)))
                for u in out.order:                                            # seams only after both ends passed
                    if "->" in u:
                        a, b = u.split("->")
                        self.assertEqual((verdict[a], verdict[b]), (LV.PASS, LV.PASS))

    def test_best_case_cost_is_one_path(self):
        pos = [["a1", "a2", "a3"], ["b1", "b2", "b3"], ["c1", "c2", "c3"]]
        score = {c: 1 for col in pos for c in col}
        out = LV.lazy_verify(pos, score, lambda us: {u: LV.PASS for u in us})
        self.assertEqual(out.path, ["a1", "b1", "c1"])                         # ties -> generation order
        self.assertEqual(len(out.order), 5)
        self.assertEqual(len(out.rounds), 1)

    def test_pending_and_no_solution_are_distinguished(self):
        pos = [["a1", "a2"], ["b1"]]
        score = {"a1": 2, "a2": 1, "b1": 1}
        v = {"a1": LV.PENDING, "a2": LV.FAIL, "b1": LV.PASS, "a1->b1": LV.PASS, "a2->b1": LV.PASS}
        out = LV.lazy_verify(pos, score, lambda us: {u: v[u] for u in us})
        self.assertEqual(out.status, "PENDING_REVIEW")
        self.assertEqual(out.path, ["a1", "b1"])
        self.assertIn("a1->b1", out.unverified_on_path)                         # never claimed as checked
        v["a1"] = LV.FAIL
        out = LV.lazy_verify(pos, score, lambda us: {u: v[u] for u in us})
        self.assertEqual(out.status, "NO_QUALIFIED")
        self.assertIsNone(out.path)

    def test_prefilter_and_blocked_edges(self):
        pos = [["a1", "a2"], ["b1", "b2"]]
        score = {"a1": 5, "a2": 1, "b1": 5, "b2": 1}
        v = {u: LV.PASS for u in units_of(pos)}
        v["a2->b1"] = LV.FAIL
        out = LV.lazy_verify(pos, score, lambda us: {u: v[u] for u in us}, prefilter_blocked={"a1"})
        self.assertEqual(out.path, ["a2", "b2"])
        self.assertNotIn("a1", out.order)                                       # prefiltered: never reviewed


if __name__ == "__main__":
    unittest.main()
