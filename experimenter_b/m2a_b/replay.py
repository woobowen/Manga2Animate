"""Offline replay of adaptive generation policies on a fully built candidate pool.

A pool built once (N positions x K_max independent candidates, all scored) is
replayed under every reveal order (K_max!^N orders).  A policy sees only the
candidates it has "paid for" and their scores; hidden candidates, their scores
and any evaluation-only labels are never visible to it.  Each reveal costs that
position's clip price.  After the policy stops, the final path is the DP optimum
over revealed candidates (qualified paths preferred), and it is evaluated with
the pool's own scores and, if given, with independent evaluation labels.

S(path) = 100 * (sum q + lambda * sum e) / (N + lambda * (N - 1)).
A path is *qualified* when no candidate fails a required fact, every q >= q_min
and every adjacent e >= e_min.

Policies (all stop when budget or K_max is exhausted):
  fixed_k(k)       reveal k per position, no adaptivity
  satisfice        stop at the first qualified path; otherwise add one candidate at
                   the earliest failing position of the best diagnostic path
  lowest_q         like satisfice, but add where the best revealed q is lowest
  middle_first     like satisfice, but always add to the middle position first
  upper_bound(r,b) plan section 4: ideal-replacement gain U_i, expected gain r*U_i,
                   choose max gain/price; after a qualified path exists stop when
                   b * r * U_i <= price for every position
  ei(b, Q, E)      expected improvement of the best S from one more candidate,
                   by Monte Carlo with empirical score samples Q (q) and E (e) frozen
                   from the development pool; stop when b * EI_i <= price
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Cand:
    id: str
    pos: int
    q: float
    fact_fail: bool = False
    pending: bool = False          # a required fact stayed UNRESOLVED after escalation (待核)


class FullPool:
    def __init__(self, positions, edges, lam=1.0, prices=None, q_min=0.5, e_min=0.5, pending_edges=()):
        """positions: list (per position) of Cand; edges: {(a_id, b_id): e} for adjacent pairs.

        pending_edges: seams whose score stayed unresolved; like pending candidates they
        block qualification but never trigger paid generation by themselves.
        """
        self.positions = positions
        self.edges = edges
        self.pending_edges = set(pending_edges)
        self.lam = lam
        self.n = len(positions)
        self.prices = prices or [1.0] * self.n
        self.q_min, self.e_min = q_min, e_min
        self.index = {c.id: i for col in positions for i, c in enumerate(col)}   # tie rule: pool order

    def key(self, path):
        return tuple(self.index.get(c.id, 99) for c in path)

    def total(self, path):
        """Exact J (Fractions when the pool holds Fractions) used for ranking; S is for display."""
        return sum(c.q for c in path) + self.lam * sum(self.edges[(a.id, b.id)] for a, b in zip(path, path[1:]))

    @classmethod
    def from_selector_pool(cls, pool_json, prices=None, q_min=0.5, e_min=0.5):
        positions = []
        for p, pos in enumerate(pool_json["positions"]):
            positions.append([Cand(c["id"], p, Fraction(c["q_exact"]) if c.get("q_exact") else float(c["q"]),
                                   bool(c.get("fact_fail")), bool(c.get("pending")))
                              for c in pos["candidates"]])
        edges = {(e["from"], e["to"]): Fraction(e["e_exact"]) if e.get("e_exact") else float(e["e"])
                 for e in pool_json["edges"]}
        pend = [(e["from"], e["to"]) for e in pool_json["edges"] if e.get("pending")]
        return cls(positions, edges, pool_json["objective"]["lambda"], prices, q_min, e_min, pend)

    def norm(self):
        return self.n + self.lam * (self.n - 1)

    def s_of(self, path, q=None, e=None) -> float:
        q = q or {c.id: c.q for c in path}
        e = e if e is not None else self.edges
        tot = sum(q[c.id] for c in path) + self.lam * sum(e[(a.id, b.id)] for a, b in zip(path, path[1:]))
        return 100.0 * tot / self.norm()

    def real_failures(self, path) -> int:
        return (sum(c.fact_fail or c.q < self.q_min for c in path)
                + sum(self.edges[(a.id, b.id)] < self.e_min for a, b in zip(path, path[1:])))

    def pending_count(self, path) -> int:
        return sum(c.pending for c in path) + sum((a.id, b.id) in self.pending_edges for a, b in zip(path, path[1:]))

    def qualified(self, path) -> bool:
        return self.real_failures(path) == 0 and self.pending_count(path) == 0

    def failures(self, path):
        """(key failures, unqualified items) used to rank diagnostic paths."""
        key = sum(c.fact_fail for c in path)
        items = sum(c.q < self.q_min for c in path) + sum(self.edges[(a.id, b.id)] < self.e_min
                                                           for a, b in zip(path, path[1:]))
        return key, items


def best_path(pool: FullPool, revealed, qualified_only, extra=None):
    """DP over revealed candidates. `extra` = (pos, q, e_left, e_right) adds a hypothetical candidate.

    Returns (S, path) of the best path, restricted to qualified paths when asked.
    Ties break on lexicographic candidate ids for determinism.
    """
    cols = [list(r) for r in revealed]
    hyp = None
    if extra is not None:
        pos, q, e_l, e_r = extra
        hyp = Cand("__hyp__", pos, q, False)
        cols[pos] = cols[pos] + [hyp]

    def q_of(c):
        return c.q

    def e_of(a, b):
        if a is hyp or b is hyp:
            other = b if a is hyp else a
            val = (e_l if a is not hyp else e_r)
            return val(other) if callable(val) else val
        return pool.edges[(a.id, b.id)]

    def node_ok(c):
        return not qualified_only or (not c.fact_fail and not c.pending and c.q >= pool.q_min)

    best = {}
    for c in cols[0]:
        if node_ok(c):
            best[c] = (q_of(c), (pool.index.get(c.id, 99),), [c])
    for p in range(1, pool.n):
        nxt = {}
        for c in cols[p]:
            if not node_ok(c):
                continue
            cand = None
            for a, (sc, key, path) in best.items():
                e = e_of(a, c)
                if qualified_only and (e < pool.e_min or (a.id, c.id) in pool.pending_edges):
                    continue
                val = sc + pool.lam * e + q_of(c)
                k2 = key + (pool.index.get(c.id, 99),)
                if cand is None or val > cand[0] or (val == cand[0] and k2 < cand[1]):
                    cand = (val, k2, path + [c])
            if cand:
                nxt[c] = cand
        best = nxt
    if not best:
        return None, None
    val, key, path = min(best.values(), key=lambda v: (-v[0], v[1]))
    return float(100 * val / pool.norm()), path


def diagnostic_path(pool, revealed):
    """All paths over revealed candidates ranked by (key failures, unqualified items, -S)."""
    best = None
    for path in itertools.product(*revealed):
        f = pool.failures(path)
        rank = (f[0], f[1], -pool.total(path), pool.key(path))
        if best is None or rank < best[0]:
            best = (rank, list(path))
    return best[1]


def pending_only_path(pool, revealed):
    """Best path with no real failure but at least one pending unit, or None.

    Such a path means the remaining doubt is about what the reviewer could see, not a
    known failure: it is sent to 待核 instead of paying for another candidate.
    """
    best = None
    for path in itertools.product(*revealed):
        if pool.real_failures(path) == 0 and pool.pending_count(path) > 0:
            key = (-pool.total(path), pool.key(path))
            if best is None or key < best[0]:
                best = (key, list(path))
    return best[1] if best else None


def _stop_for_review(pool, revealed):
    return best_path(pool, revealed, qualified_only=True)[1] is None and pending_only_path(pool, revealed) is not None


# ---------------------------------------------------------------- policies

class Policy:
    name = "policy"

    def choose(self, pool, revealed, remaining, spent, budget):
        raise NotImplementedError


class FixedK(Policy):
    def __init__(self, k):
        self.k, self.name = k, f"fixed_k{k}"

    def choose(self, pool, revealed, remaining, spent, budget):
        for p in range(pool.n):
            if len(revealed[p]) < self.k and remaining[p]:
                return p
        return None


def _can_add(pool, remaining, spent, budget, p):
    return bool(remaining[p]) and spent + pool.prices[p] <= budget + 1e-9


class Satisfice(Policy):
    """Stop at the first qualified path; else fix the earliest failure of the diagnostic path."""
    name = "satisfice"

    def target(self, pool, revealed, remaining, spent, budget):
        path = diagnostic_path(pool, revealed)
        bad = []
        for i, c in enumerate(path):
            if c.fact_fail or c.q < pool.q_min:            # pending alone never triggers generation
                bad.append((i, i))
            if i + 1 < len(path) and pool.edges[(c.id, path[i + 1].id)] < pool.e_min:
                # seam failure: add to the side whose best revealed q is lower; tie -> earlier
                lo = min((i, i + 1), key=lambda j: (max(x.q for x in revealed[j]), j))
                bad.append((i, lo))
        for _, p in sorted(bad):
            if _can_add(pool, remaining, spent, budget, p):
                return p
        for _, p in sorted(bad):              # preferred side full: try the other side of a seam
            for alt in (p - 1, p + 1):
                if 0 <= alt < pool.n and _can_add(pool, remaining, spent, budget, alt):
                    return alt
        return None

    def choose(self, pool, revealed, remaining, spent, budget):
        if best_path(pool, revealed, qualified_only=True)[1] is not None or _stop_for_review(pool, revealed):
            return None
        return self.target(pool, revealed, remaining, spent, budget)


class LowestQ(Satisfice):
    name = "lowest_q"

    def target(self, pool, revealed, remaining, spent, budget):
        order = sorted(range(pool.n), key=lambda p: (max(c.q for c in revealed[p]), p))
        return next((p for p in order if _can_add(pool, remaining, spent, budget, p)), None)


class MiddleFirst(Satisfice):
    name = "middle_first"

    def target(self, pool, revealed, remaining, spent, budget):
        mid = pool.n // 2
        order = sorted(range(pool.n), key=lambda p: (abs(p - mid), p))
        return next((p for p in order if _can_add(pool, remaining, spent, budget, p)), None)


def _gain_upper(pool, revealed, p):
    """Ideal replacement at p: q=1 and e=1 to every revealed neighbour."""
    cur, _ = best_path(pool, revealed, qualified_only=True)
    new, _ = best_path(pool, revealed, qualified_only=True, extra=(p, 1.0, 1.0, 1.0))
    return (new or 0.0) - (cur or 0.0), cur


class UpperBound(Policy):
    def __init__(self, r, b):
        self.r, self.b = r, b
        self.name = f"upper_bound_r{r}_b{b}"

    def choose(self, pool, revealed, remaining, spent, budget):
        if _stop_for_review(pool, revealed):
            return None
        qualified = best_path(pool, revealed, qualified_only=True)[1] is not None
        options = []
        for p in range(pool.n):
            if not _can_add(pool, remaining, spent, budget, p):
                continue
            u, _ = _gain_upper(pool, revealed, p)
            g = self.r * u
            if qualified and self.b * g <= pool.prices[p] + 1e-12:
                continue
            options.append((-(g / pool.prices[p]), pool.prices[p], len(revealed[p]), p))
        if not options:
            return None
        if not qualified:
            return Satisfice().target(pool, revealed, remaining, spent, budget) if all(
                o[0] == 0 for o in options) else min(options)[3]
        return min(options)[3]


class ExpectedImprovement(Policy):
    def __init__(self, b, q_samples, e_samples, n_mc=200, seed=0):
        self.b, self.Q, self.E, self.n_mc, self.seed = b, list(q_samples), list(e_samples), n_mc, seed
        self.name = f"ei_b{b}"

    def _ei(self, pool, revealed, p, cur):
        rng = random.Random(f"{self.seed}-{p}-{len(revealed[p])}")
        gain = qual = 0.0
        for _ in range(self.n_mc):
            q = rng.choice(self.Q)
            el, er = {}, {}

            def left(other, el=el):
                return el.setdefault(other.id, rng.choice(self.E))

            def right(other, er=er):
                return er.setdefault(other.id, rng.choice(self.E))
            new, path = best_path(pool, revealed, qualified_only=True, extra=(p, q, left, right))
            if new is not None:
                qual += 1
                gain += max(0.0, new - (cur or 0.0)) if cur is not None else new
        return gain / self.n_mc, qual / self.n_mc

    def choose(self, pool, revealed, remaining, spent, budget):
        if _stop_for_review(pool, revealed):
            return None
        cur, _ = best_path(pool, revealed, qualified_only=True)
        options = []
        for p in range(pool.n):
            if not _can_add(pool, remaining, spent, budget, p):
                continue
            ei, pq = self._ei(pool, revealed, p, cur)
            if cur is None:
                options.append((-(pq / pool.prices[p]), pool.prices[p], len(revealed[p]), p))
            elif self.b * ei > pool.prices[p] + 1e-12:
                options.append((-(ei / pool.prices[p]), pool.prices[p], len(revealed[p]), p))
        if not options:
            return None
        if cur is None and all(o[0] == 0 for o in options):
            return Satisfice().target(pool, revealed, remaining, spent, budget)
        return min(options)[3]


# ---------------------------------------------------------------- runner

def run_order(pool: FullPool, order, policy: Policy, k_max=3, budget=float("inf"), eval_scores=None):
    """Replay one reveal order. `order[p]` lists candidate ids of position p in reveal order."""
    by_id = {c.id: c for col in pool.positions for c in col}
    revealed = [[by_id[order[p][0]]] for p in range(pool.n)]
    remaining = [[by_id[i] for i in order[p][1:k_max]] for p in range(pool.n)]
    spent = sum(pool.prices)
    steps = []
    while True:
        p = policy.choose(pool, revealed, remaining, spent, budget)
        if p is None or not _can_add(pool, remaining, spent, budget, p):
            break
        revealed[p].append(remaining[p].pop(0))
        spent += pool.prices[p]
        steps.append(p)
    s_q, path = best_path(pool, revealed, qualified_only=True)
    qualified = path is not None
    status = "QUALIFIED"
    if not qualified:
        pend = pending_only_path(pool, revealed)
        if pend is not None:
            path, s_q, status = pend, pool.s_of(pend), "PENDING_REVIEW"
        else:
            s_q, path = best_path(pool, revealed, qualified_only=False)
            status = "NO_QUALIFIED"
    n_gen = sum(len(r) for r in revealed)
    n_edges = sum(len(revealed[p]) * len(revealed[p + 1]) for p in range(pool.n - 1))
    res = {"policy": policy.name, "path": [c.id for c in path], "qualified": qualified, "status": status,
           "S": round(s_q, 3),
           "spent": round(spent, 4), "n_generated": n_gen, "steps": steps, "rounds": 1 + len(steps),
           "q_evals": n_gen, "e_evals": n_edges}
    if eval_scores:
        q, e = eval_scores
        res["S_eval"] = round(pool.s_of(path, q=q, e=e), 3)
    return res


def all_orders(pool: FullPool, k_max=3):
    perms = [list(itertools.permutations([c.id for c in col][:k_max])) for col in pool.positions]
    for combo in itertools.product(*perms):
        yield [list(x) for x in combo]


def summarize(results):
    n = len(results)
    def m(key):
        return round(sum(r[key] for r in results) / n, 3)
    sp = sorted(r["spent"] for r in results)
    out = {"orders": n, "mean_spent": m("spent"), "p10_spent": sp[int(0.1 * (n - 1))], "p90_spent": sp[int(0.9 * (n - 1))],
           "mean_generated": m("n_generated"), "qualified_rate": round(sum(r["qualified"] for r in results) / n, 3),
           "mean_S": m("S"), "mean_rounds": m("rounds"), "mean_q_evals": m("q_evals"), "mean_e_evals": m("e_evals")}
    if "S_eval" in results[0]:
        out["mean_S_eval"] = m("S_eval")
    return out
