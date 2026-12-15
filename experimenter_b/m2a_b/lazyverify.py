"""Visual-ranked lazy verification (VRLV): the R07 main selector.

Problem.  N story positions, K candidates each.  A path P = (c_1, ..., c_N) is *qualified* when
every candidate passes the segment gate (J3: no majority FAIL on a required fact, not pending,
q >= 0.5) and every adjacent pair passes the seam gate (J1: not pending, e >= 0.5).  Among
qualified paths we want the one with the largest visual score

    V(P) = sum_i v(c_i)                         (v = DINOv2 ordered local storyboard match)

ties broken by the smallest within-position index tuple (generation order).  The review verdicts
only gate; they never enter the ranking.  Evaluating every gate costs N*K + (N-1)*K^2 review
units (27 for 3 x 3), each with k samples.

Algorithm (LazySP-style constraint generation).
    blocked <- candidates excluded by free prefilters (e.g. reversed storyboard order)
    repeat
        P* <- DP over candidates/edges not in `blocked`, maximising V (O(N K^2))
        if no P*: stop (see 'no solution' below)
        U  <- units of P* (its N candidates, then its N-1 seams) never verified before
        if U is empty: return P*                     (every unit of P* already passed)
        verify the candidates in U (one parallel wave), then the seams in U whose two ends passed
        every unit that does not PASS (FAIL, or PENDING after the escalation protocol) is blocked
Verdicts are cached: a unit is reviewed at most once, with fixed sample ids.

Correctness.  Let Q be the set of qualified paths under the cached verdicts that a full review
would produce.  Invariant: a unit is blocked only if its verdict is not PASS, so no path in Q uses
a blocked unit, i.e. Q is a subset of the remaining paths R.  DP returns max_R V with the shared tie
rule.  When P* has no unverified unit and all its units passed, P* is in Q; because Q is a subset of R
and P* is optimal over R, P* is optimal over Q with the same tie rule -- exactly the answer of
reviewing everything and maximising V over Q.  The argument needs (a) V does not depend on review
results and (b) a unit's verdict is the same whenever it is asked (cache, fixed samples).  It does
NOT hold if review scores are added to the ranking objective (then optimistic bounds are needed,
as in UA-DP) or if a unit is re-reviewed with fresh random samples.

Termination and cost.  Each round verifies at least one new unit or returns, so there are at most
N*K + (N-1)*K^2 rounds; each round costs one DP, O(N K^2).  Review cost in the best case is N + (N-1)
units (one path, all pass), in the worst case every unit (same as full review).  Candidates are
verified before their seams so that a failed candidate never costs seam reviews.  The price is one
extra waiting batch: on the R07 pools no candidate failed, both orders used the same calls, and the
candidates-first order waited 0-60 s longer in a latency replay (calls of uneven length pack less
tightly into 3 concurrent slots when sent in two batches).

No solution.  If DP finds no path: if some blocked unit is PENDING (not a confirmed failure) and a
path exists when only FAIL units are blocked, the status is PENDING_REVIEW (that path, with its
pending and still-unverified units listed); otherwise NO_QUALIFIED.  An unverified unit is never
reported as qualified.
"""

from __future__ import annotations

from dataclasses import dataclass, field

PASS, FAIL, PENDING = "PASS", "FAIL", "PENDING"


def edge_key(a, b):
    return f"{a}->{b}"


def path_units(path):
    return list(path) + [edge_key(a, b) for a, b in zip(path, path[1:])]


def best_path(positions, score, blocked=frozenset()):
    """Max sum of node scores over paths avoiding blocked candidates and blocked 'a->b' edges.
    Exact comparison of the given scores; ties -> smallest index tuple.  Returns (total, path) or (None, None)."""
    layer = {}
    for i, c in enumerate(positions[0]):
        if c not in blocked:
            layer[c] = (score[c], (i,), (c,))
    for col in positions[1:]:
        nxt = {}
        for i, c in enumerate(col):
            if c in blocked:
                continue
            opts = [(v + score[c], key + (i,), path + (c,)) for a, (v, key, path) in layer.items()
                    if edge_key(a, c) not in blocked]
            if opts:
                nxt[c] = min(opts, key=lambda t: (-t[0], t[1]))
        layer = nxt
        if not layer:
            return None, None
    if not layer:
        return None, None
    v, _, path = min(layer.values(), key=lambda t: (-t[0], t[1]))
    return v, list(path)


@dataclass
class Outcome:
    status: str                          # QUALIFIED | PENDING_REVIEW | NO_QUALIFIED
    path: list | None
    verdicts: dict = field(default_factory=dict)        # unit -> PASS / FAIL / PENDING
    order: list = field(default_factory=list)           # units in the order they were verified
    rounds: list = field(default_factory=list)          # per round: path, units verified
    unverified_on_path: list = field(default_factory=list)


def lazy_verify(positions, score, verify, prefilter_blocked=(), nodes_first=True):
    """verify(units) -> {unit: PASS|FAIL|PENDING}; called once per wave with units not yet verified.
    The caller does the reviews (live) or replays stored samples (offline) and keeps the cost."""
    blocked = set(prefilter_blocked)
    verdicts = {}
    out = Outcome("NO_QUALIFIED", None)
    while True:
        _, path = best_path(positions, score, frozenset(blocked))
        if path is None:
            break
        todo = [u for u in path_units(path) if u not in verdicts]
        if not todo:
            out.status, out.path = "QUALIFIED", path
            break
        nodes = [u for u in todo if "->" not in u]
        edges = [u for u in todo if "->" in u]
        waves = [nodes, edges] if nodes_first else [nodes + edges]
        done = []
        for w, units in enumerate(waves):
            if w == 1:      # seams only where both ends passed
                units = [e for e in units if all(verdicts.get(x) == PASS for x in e.split("->"))]
            if not units:
                continue
            res = verify(units)
            for u in units:
                verdicts[u] = res[u]
                out.order.append(u)
                done.append(u)
                if res[u] != PASS:
                    blocked.add(u)
        out.rounds.append({"path": path, "verified": done})
    out.verdicts = verdicts
    if out.status != "QUALIFIED":
        fails = {u for u, v in verdicts.items() if v == FAIL} | set(prefilter_blocked)
        if any(v == PENDING for v in verdicts.values()):
            _, p = best_path(positions, score, frozenset(fails))
            if p is not None:
                out.status, out.path = "PENDING_REVIEW", p
                out.unverified_on_path = [u for u in path_units(p) if u not in verdicts]
    return out


def full_answer(positions, score, verdict_of, prefilter_blocked=()):
    """Reference: review every unit, then maximise V over qualified paths (same tie rule)."""
    blocked = set(prefilter_blocked)
    for col in positions:
        for c in col:
            if verdict_of(c) != PASS:
                blocked.add(c)
    for p in range(len(positions) - 1):
        for a in positions[p]:
            for b in positions[p + 1]:
                if verdict_of(edge_key(a, b)) != PASS:
                    blocked.add(edge_key(a, b))
    return best_path(positions, score, frozenset(blocked))[1]
