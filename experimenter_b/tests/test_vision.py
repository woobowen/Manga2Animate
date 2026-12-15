"""Vision-module checks that need no model files (skipped when numpy / OpenCV are not installed)."""

import itertools
import unittest

try:
    import numpy as np
    from m2a_b import motion as M, vision as V
except ImportError:            # stdlib-only environment: the vision extras are optional
    np = None


@unittest.skipIf(np is None, "vision extras (numpy, opencv, onnxruntime) not installed")
class OrderedAlignTest(unittest.TestCase):
    def brute(self, S, min_run):
        T, Mn = S.shape
        best = None
        for cuts in itertools.combinations(range(1, T), Mn - 1):
            b = (0,) + cuts + (T,)
            if any(b[i + 1] - b[i] < min_run for i in range(Mn)):
                continue
            sc = sum(S[b[i]:b[i + 1], i].sum() for i in range(Mn)) / T
            if best is None or sc > best[0] + 1e-12:
                best = (sc, list(cuts))
        return best

    def test_matches_brute_force(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            T, Mn = rng.integers(4, 12), rng.integers(1, 4)
            S = rng.random((T, Mn))
            r = V.ordered_align(S, 2)
            b = self.brute(S, 2 if T >= 2 * Mn else max(1, T // Mn))
            self.assertAlmostEqual(r["score"], b[0], places=9)

    def test_order_gap_detects_reversal(self):
        S = np.array([[0.9, 0.2]] * 5 + [[0.2, 0.9]] * 5)
        o = V.order_scores(S)
        self.assertGreater(o["order_gap"], 0.4)       # reverse best = 0.41 with min_run 2
        self.assertEqual(o["cuts"], [5])
        self.assertLess(V.order_scores(S[::-1])["order_gap"], -0.4)

    def test_six_panels(self):
        S = np.full((24, 6), 0.1)
        for m in range(6):
            S[4 * m:4 * m + 4, m] = 0.9
        r = V.ordered_align(S, 2)
        self.assertEqual(r["cuts"], [4, 8, 12, 16, 20])

    def test_box_patches(self):
        feat = {"grid": (16, 28), "patches": np.zeros((448, 4))}
        idx = V.box_patches(feat, (0, 0, 640, 360), (720, 1280))
        self.assertEqual(len(idx), 8 * 14)


@unittest.skipIf(np is None, "vision extras not installed")
class MotionTest(unittest.TestCase):
    def test_static_and_cut(self):
        rng = np.random.default_rng(1)
        a = (rng.random((180, 320, 3)) * 255).astype(np.uint8)
        b = (rng.random((180, 320, 3)) * 255).astype(np.uint8)
        frames = [a] * 10 + [b] * 10
        ser = M.pair_series(frames, 24.0)
        self.assertEqual(M.cuts(ser), [9])
        s = M.summarize(ser)
        self.assertGreaterEqual(s["longest_static_s"], 9 / 24)


if __name__ == "__main__":
    unittest.main()
