"""Review-budget strategies for path selection with noisy, repeatable unit scores.

A unit is a candidate (node score q) or an adjacent pair (seam score e).  Each unit
has a stream of independent review samples; drawing one costs one model call.  All
strategies choose a path maximising J = sum q + lam * sum e over legal paths.

  full_k(k)     draw k samples for every unit, then DP on the means (one batch round)
  lazy_k(k)     LazySP-style: every node gets k samples up front; seams start at the
                optimistic bound 1 and only seams on the current DP winner are drawn
                (k samples each), until the winner is fully evaluated
  uadp(...)     uncertainty-aware lazy DP (this project): every unit starts unknown
                (bounds [0, 1]); after n samples a unit's interval is
                mean +- z * sigma / sqrt(n) (sigma from an independent calibration set).
                Each round: P* = DP on optimistic estimates, C = best UCB path that
                differs from P*.  Stop when LCB(P*) >= UCB(C) - eps.  Otherwise draw one
                more sample for the widest units in the symmetric difference of P* and C
                (at most `batch` units per round, each unit capped at n_max samples).

Qualification (R06.1): the final choice of every strategy goes through scoring.select on the
samples that strategy actually drew: majority-FAIL facts, pending units (unresolved facts,
too few valid samples, undrawn) and q < q_min / e < e_min are excluded.  If no path
qualifies the status is PENDING_REVIEW or NO_QUALIFIED -- never a silent fallback.
Samples that were requested but returned no valid score stay in the stream as None:
they cost a call and tokens, are not averaged, and are not replaced by later samples.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from fractions import Fraction

from . import scoring as S


@dataclass
class Unit:
    id: str
    kind: str                     # "node" | "edge"
    values: list                  # sample stream (q or e) in fixed draw order; None = request made, no valid score
    tokens: list                  # tokens of each sample (failed requests still cost tokens)
    seconds: list                 # latency of each sample
    fact_votes: list = field(default_factory=list)   # per sample: dict fact_id -> status (nodes only)
    escalation: list = field(default_factory=list)   # denser-frame samples (scoring.Sample), facts only

    def record(self, n):
        """First n drawn samples as a scoring.UnitRecord (sample ids d1..dn)."""
        rec = S.UnitRecord(self.id, self.kind)
        for i in range(n):
            v = self.values[i]
            val = None if v is None else (v if isinstance(v, Fraction) else Fraction(v).limit_denominator(36))
            facts = self.fact_votes[i] if i < len(self.fact_votes) else {}
            rec.samples[f"d{i + 1}"] = S.Sample(f"d{i + 1}", val, facts, self.tokens[i], self.seconds[i],
                                                "ok" if val is not None else "no_score")
        for j, e in enumerate(self.escalation):
            rec.escalation[f"e{j + 1}"] = e
        return rec


class Budgeted:
    """Tracks draws per unit, calls, tokens and rounds."""

    def __init__(self, units, concurrency=3):
        self.units = units
        self.n = {u: 0 for u in units}
        self.calls = 0
        self.tokens = 0
        self.rounds = 0
        self.wall = 0.0
        self.concurrency = concurrency

    def draw_round(self, requests):
        """requests: list of (unit_id, count). One round; returns False if nothing could be drawn."""
        lat = []
        for uid, cnt in requests:
            u = self.units[uid]
            for _ in range(cnt):
                if self.n[uid] >= len(u.values):
                    break
                i = self.n[uid]
                self.n[uid] += 1
                self.calls += 1
                self.tokens += u.tokens[i]
                lat.append(u.seconds[i])
        if not lat:
            return False
        self.rounds += 1
        lat.sort(reverse=True)
        # calls run `concurrency` at a time; a round lasts as long as its slowest wave
        self.wall += sum(lat[i] for i in range(0, len(lat), self.concurrency))
        return True

    def valid(self, uid):
        return [v for v in self.units[uid].values[: self.n[uid]] if v is not None]

    def mean(self, uid):
        v = self.valid(uid)
        return sum(v) / len(v) if v else None

    def verdict(self, uid, required=()):
        return S.verdict(self.units[uid].record(self.n[uid]), [f"d{i + 1}" for i in range(self.n[uid])],
                         required if self.units[uid].kind == "node" else ())


def _majority_fail(votes):
    if not votes:
        return False
    keys = set().union(*votes)
    return any(sum(v.get(f) == "FAIL" for v in votes) * 2 > len(votes) for f in keys)


def _majority_unresolved(votes, required):
    if not votes:
        return True
    for f in required:
        st = [v.get(f, "MISSING") for v in votes]
        if not any(sum(x == s for x in st) * 2 > len(st) for s in ("PASS", "PARTIAL", "FAIL")):
            return True
    return False


def _index_key(positions, path):
    return tuple(positions[p].index(c) for p, c in enumerate(path))


def dp(positions, node_score, edge_score, lam, allowed=lambda c: True, exclude_path=None,
       edge_allowed=lambda a, b: True):
    """Best path (and score) over positions of candidate ids.  Exact comparison; ties -> smallest
    within-position index tuple (scoring tie rule).  `exclude_path` forbids one exact path:
    implemented by keeping the best two prefixes per state."""
    key = lambda x: (-x[0], _index_key(positions, x[1]))
    best = {}
    for c in positions[0]:
        if allowed(c):
            best[c] = [(node_score(c), (c,))]
    for p in range(1, len(positions)):
        nxt = {}
        for c in positions[p]:
            if not allowed(c):
                continue
            cand = []
            for a, lst in best.items():
                if not edge_allowed(a, c):
                    continue
                for sc, path in lst:
                    cand.append((sc + lam * edge_score(a, c) + node_score(c), path + (c,)))
            cand.sort(key=key)
            if cand:
                nxt[c] = cand[:2]
        best = nxt
    finals = sorted((x for lst in best.values() for x in lst), key=key)
    for sc, path in finals:
        if exclude_path is None or list(path) != list(exclude_path):
            return sc, list(path)
    return None, None


def _edge_key(a, b):
    return f"{a}->{b}"


def _path_units(path):
    return set(path) | {_edge_key(a, b) for a, b in zip(path, path[1:])}


class _Search:
    """Node / edge filters used *during* search: drop what the drawn samples already rule out
    (majority FAIL, too-low mean, unresolved after the unit's full sample cap).  Undrawn units stay
    optimistic.  The final choice applies the full scoring graph."""

    def __init__(self, B, required, q_min, e_min, cap):
        self.B, self.required, self.q_min, self.e_min, self.cap = B, required, q_min, e_min, cap

    def capped(self, u):
        return self.B.n[u] >= min(self.cap, len(self.B.units[u].values))

    def node(self, c):
        B = self.B
        if B.n[c] == 0:
            return True
        v = B.verdict(c, self.required.get(c, []))
        if v.fact_fail or (v.value is not None and v.value < self.q_min):
            return False
        return not (v.pending and self.capped(c))        # still pending after its last allowed draw

    def pending_node(self, c):
        return self.B.n[c] > 0 and self.B.verdict(c, self.required.get(c, [])).pending

    def edge(self, a, b):
        k = _edge_key(a, b)
        if self.B.n[k] == 0:
            return True
        m = self.B.mean(k)
        if m is None:                      # drawn but no valid score: retry while allowed, else pending
            return not self.capped(k)
        return m >= self.e_min


def final_choice(positions, B, lam, required, q_min=S.Q_MIN, e_min=S.E_MIN):
    """Unified selection on drawn samples (scoring.select).  Undrawn units are pending.
    Returns (path, status, info) with status QUALIFIED / PENDING_REVIEW / NO_QUALIFIED."""
    vd = {}
    for uid, u in B.units.items():
        if B.n[uid]:
            vd[uid] = B.verdict(uid, required.get(uid, []))
        else:
            vd[uid] = S.Verdict(uid, u.kind, None, 0, 0, pending=True, reasons=["not drawn"])
    g = S.build_graph(positions, vd, lam, q_min, e_min)
    res = S.select(g)
    return res["path"], res["status"], res


def _result(B, positions, lam, required, q_min, e_min, **extra):
    path, status, info = final_choice(positions, B, lam, required, q_min, e_min)
    out = {"path": path, "status": status, "qualified": status == "QUALIFIED", "calls": B.calls, "tokens": B.tokens,
           "rounds": B.rounds, "wall_s": B.wall, "exact_ties": info.get("exact_ties")}
    out.update(extra)
    return out


def full_k(positions, units, lam, k, required, concurrency=3, q_min=S.Q_MIN, e_min=S.E_MIN):
    B = Budgeted(units, concurrency)
    B.draw_round([(u, k) for u in units])
    return _result(B, positions, lam, required, q_min, e_min)


def lazy_k(positions, units, lam, k, required, concurrency=3, q_min=S.Q_MIN, e_min=S.E_MIN):
    B = Budgeted(units, concurrency)
    B.draw_round([(c, k) for col in positions for c in col])
    srch = _Search(B, required, q_min, e_min, k)
    while True:
        ns = lambda c: B.mean(c) if B.mean(c) is not None else Fraction(1)
        es = lambda a, b: B.mean(_edge_key(a, b)) if B.n[_edge_key(a, b)] and B.mean(_edge_key(a, b)) is not None else Fraction(1)
        _, path = dp(positions, ns, es, lam, srch.node, edge_allowed=srch.edge)
        if path is None:
            break
        todo = [_edge_key(a, b) for a, b in zip(path, path[1:]) if B.n[_edge_key(a, b)] == 0]
        if not todo or not B.draw_round([(e, k) for e in todo]):
            break
    return _result(B, positions, lam, required, q_min, e_min)


def uadp(positions, units, lam, required, sigma_node, sigma_edge, z=1.0, eps=0.05, n_max=3, batch=3,
         concurrency=3, max_rounds=200, q_min=S.Q_MIN, e_min=S.E_MIN):
    B = Budgeted(units, concurrency)
    sig = {u: (sigma_node if units[u].kind == "node" else sigma_edge) for u in units}
    srch = _Search(B, required, q_min, e_min, n_max)

    def bounds(u):
        n = len(B.valid(u))
        if n == 0:
            return 0.0, Fraction(1), 1.0           # lcb, est, ucb
        m = B.mean(u)
        w = z * sig[u] / math.sqrt(n)
        return max(0.0, float(m) - w), m, min(1.0, float(m) + w)

    def width(u):
        lo, _, hi = bounds(u)
        return hi - lo

    for _ in range(max_rounds):
        est_n = lambda c: bounds(c)[1]
        est_e = lambda a, b: bounds(_edge_key(a, b))[1]
        ucb_n = lambda c: bounds(c)[2]
        ucb_e = lambda a, b: bounds(_edge_key(a, b))[2]
        _, star = dp(positions, est_n, est_e, lam, srch.node, edge_allowed=srch.edge)
        if star is None:
            break
        _, chal = dp(positions, ucb_n, ucb_e, lam, srch.node, exclude_path=star, edge_allowed=srch.edge)
        lcb_star = sum(bounds(c)[0] for c in star) + lam * sum(bounds(_edge_key(a, b))[0] for a, b in zip(star, star[1:]))
        need = [u for u in _path_units(star) if not B.valid(u)]       # P* itself must have a valid score
        need += [c for c in star if c not in need and srch.pending_node(c)]   # and no unresolved fact
        if chal is not None:
            ucb_chal = sum(ucb_n(c) for c in chal) + lam * sum(ucb_e(a, b) for a, b in zip(chal, chal[1:]))
            if not need and lcb_star >= ucb_chal - eps:
                break
            diff = _path_units(star) ^ _path_units(chal)
        else:
            if not need:
                break
            diff = set()
        pool = [u for u in (set(need) | diff) if B.n[u] < min(n_max, len(units[u].values))]
        if not pool:
            break
        pool.sort(key=lambda u: (B.n[u] > 0, -width(u), u))       # unevaluated first, then widest
        if not B.draw_round([(u, 1) for u in pool[:batch]]):
            break
    return _result(B, positions, lam, required, q_min, e_min,
                   samples_per_unit={u: B.n[u] for u in units if B.n[u]})


def path_score(path, node_mean, edge_mean, lam):
    return sum(node_mean[c] for c in path) + lam * sum(edge_mean[_edge_key(a, b)] for a, b in zip(path, path[1:]))


def all_paths(positions):
    return [list(p) for p in itertools.product(*positions)]
