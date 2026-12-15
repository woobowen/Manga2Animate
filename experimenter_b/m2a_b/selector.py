"""Fixed candidate pool → choose one candidate per position (S01 / S02 / S03 / S06).

Objective (the only thing "optimal" refers to here):

    J(path) = sum_i q[c_i]  +  lambda * sum_i e[c_i, c_{i+1}]

q is a per-candidate score, e an adjacent-compatibility score. Both are inputs:
this module never invents or defaults a missing score. Four strategies share the
same pool and the same q/e:

  independent  best q at each position, edges ignored (may produce an illegal path)
  greedy       best q at position 1, then best q + lambda*e given the previous pick
               (the shape of upstream's sequential pick_winner, but on shared scores)
  dp           exact maximiser of J over legal paths (Viterbi, O(N*K^2))
  brute_force  enumerate every combination; used to verify dp and rank paths

Legality: a candidate whose `conditioned_on` lists predecessor ids (e.g. it was
generated from that predecessor's last frame) may only follow one of those ids.
`conditioned_on: null` means a common/fixed condition, so any predecessor is legal.

Ties are broken deterministically: higher J first, then the lexicographically
smallest tuple of candidate indices (pool order). dp and brute_force use the same
rule, so they must return the identical path.

R06.1 unification (same rules as m2a_b.scoring, used by every other entry point):
- scores may be given exactly (`q_exact` / `e_exact` as "num/den" strings); they are
  then compared as fractions, so no rounding of inputs can create or break a tie;
- with constraints on, a candidate is excluded when it has a confirmed fact failure,
  is `pending` (待核: unresolved fact or too few valid review samples) or has
  q < objective.q_min; an adjacent step is illegal when the seam is `pending` or
  e < objective.e_min.  Pending is never counted as passed nor as a confirmed error.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

EPS = 1e-9
STRATEGIES = ("independent", "greedy", "dp")


class PoolError(ValueError):
    """The pool file is malformed or a required score is missing."""


@dataclass
class Candidate:
    id: str
    position: int
    index: int                      # order within its position (pool order)
    q: float
    fact_fail: bool = False         # S03: confirmed violation of a required manga fact
    pending: bool = False           # 待核: unresolved required fact / too few valid samples
    conditioned_on: list | None = None
    generation_order: int | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class Pool:
    pool_id: str
    kind: str
    lam: float
    positions: list                 # list[list[Candidate]]
    edges: dict                     # (from_id, to_id) -> float | Fraction
    by_id: dict
    q_min: float | None = None
    e_min: float | None = None
    blocked: set = field(default_factory=set)   # seams pending or below e_min

    @property
    def n_positions(self):
        return len(self.positions)


def load_pool(source) -> Pool:
    data = json.loads(Path(source).read_text(encoding="utf-8")) if not isinstance(source, dict) else source
    kind = data.get("kind")
    if not kind:
        raise PoolError("pool needs a 'kind' (e.g. CONSTRUCTED_TEST_DATA_NOT_RESULT or REAL_POOL)")
    lam = data.get("objective", {}).get("lambda")
    if not isinstance(lam, (int, float)) or lam < 0:
        raise PoolError("objective.lambda must be a non-negative number")

    raw_positions = sorted(data.get("positions", []), key=lambda p: p["position"])
    if not raw_positions:
        raise PoolError("pool has no positions")
    expected = list(range(1, len(raw_positions) + 1))
    if [p["position"] for p in raw_positions] != expected:
        raise PoolError(f"positions must be numbered 1..N without gaps, got {[p['position'] for p in raw_positions]}")

    positions, by_id = [], {}
    for p in raw_positions:
        cands = []
        for idx, c in enumerate(p.get("candidates", [])):
            cid = c.get("id")
            if not cid or cid in by_id:
                raise PoolError(f"candidate id missing or duplicated: {cid!r}")
            q = Fraction(c["q_exact"]) if c.get("q_exact") is not None else c.get("q")
            if not isinstance(q, (int, float, Fraction)):
                raise PoolError(f"candidate {cid}: q score missing (scores are never defaulted)")
            cond = c.get("conditioned_on")
            if cond is not None and not isinstance(cond, list):
                raise PoolError(f"candidate {cid}: conditioned_on must be null or a list of ids")
            known = {"id", "q", "q_exact", "fact_fail", "pending", "conditioned_on", "generation_order"}
            cand = Candidate(
                id=cid, position=p["position"], index=idx, q=q if isinstance(q, Fraction) else float(q),
                fact_fail=bool(c.get("fact_fail", False)), pending=bool(c.get("pending", False)), conditioned_on=cond,
                generation_order=c.get("generation_order"),
                meta={k: v for k, v in c.items() if k not in known},
            )
            by_id[cid] = cand
            cands.append(cand)
        positions.append(cands)

    for cand in by_id.values():
        for pred in cand.conditioned_on or []:
            if pred not in by_id or by_id[pred].position != cand.position - 1:
                raise PoolError(f"candidate {cand.id}: conditioned_on {pred!r} is not a candidate at position {cand.position - 1}")

    edges, pending_edges = {}, set()
    for e in data.get("edges", []):
        a, b = e.get("from"), e.get("to")
        val = Fraction(e["e_exact"]) if e.get("e_exact") is not None else e.get("e")
        if a not in by_id or b not in by_id:
            raise PoolError(f"edge references unknown candidate: {a!r} -> {b!r}")
        if by_id[b].position != by_id[a].position + 1:
            raise PoolError(f"edge {a} -> {b} is not between adjacent positions")
        if not isinstance(val, (int, float, Fraction)):
            raise PoolError(f"edge {a} -> {b}: e score missing")
        if (a, b) in edges:
            raise PoolError(f"duplicate edge {a} -> {b}")
        edges[(a, b)] = val if isinstance(val, Fraction) else float(val)
        if e.get("pending"):
            pending_edges.add((a, b))

    obj = data.get("objective", {})
    q_min, e_min = obj.get("q_min"), obj.get("e_min")
    blocked = set(pending_edges) | ({k for k, v in edges.items() if v < e_min} if e_min is not None else set())
    lam_v = Fraction(lam) if isinstance(lam, int) else float(lam)
    return Pool(data.get("pool_id") or "unnamed", kind, lam_v, positions, edges, by_id, q_min, e_min, blocked)


# ---------------------------------------------------------------- helpers
def is_legal_step(prev: Candidate, nxt: Candidate) -> bool:
    return nxt.conditioned_on is None or prev.id in nxt.conditioned_on


def step_rule(pool: Pool, apply_constraints: bool):
    """Legal adjacent step: conditioned_on dependency, plus seam qualification when constraints are on."""
    if not apply_constraints:
        return is_legal_step
    return lambda a, b: is_legal_step(a, b) and (a.id, b.id) not in pool.blocked


def node_qualified(pool: Pool, c: Candidate) -> bool:
    return not (c.fact_fail or c.pending or (pool.q_min is not None and c.q < pool.q_min))


def eligible(pool: Pool, apply_fact_constraints: bool):
    """Candidates allowed at each position.  With constraints on: no confirmed fact failure,
    not pending, q >= q_min (if the pool sets q_min).  Otherwise every candidate is scored."""
    return [[c for c in cands if not apply_fact_constraints or node_qualified(pool, c)] for cands in pool.positions]


def edge_score(pool: Pool, a: Candidate, b: Candidate) -> float:
    try:
        return pool.edges[(a.id, b.id)]
    except KeyError:
        raise PoolError(f"edge score missing for legal pair {a.id} -> {b.id}; score it or mark the pair illegal via conditioned_on") from None


def _better(score, key, best_score, best_key):
    """Higher score wins; within EPS, the smaller index tuple wins."""
    if best_score is None or score > best_score + EPS:
        return True
    return abs(score - best_score) <= EPS and key < best_key


def evaluate_path(pool: Pool, path_ids) -> dict:
    """Score any given path (e.g. upstream's own pick) under the shared objective."""
    path = [pool.by_id[i] for i in path_ids]
    if [c.position for c in path] != list(range(1, pool.n_positions + 1)):
        raise PoolError("a path must contain exactly one candidate per position, in order")
    illegal = [f"{a.id}->{b.id}" for a, b in zip(path, path[1:]) if not is_legal_step(a, b)]
    q_sum = sum(c.q for c in path)
    if illegal:
        return {"path": list(path_ids), "legal": False, "illegal_steps": illegal,
                "objective": None, "q_sum": q_sum, "e_sum": None,
                "fact_fail_ids": [c.id for c in path if c.fact_fail]}
    e_sum = sum(edge_score(pool, a, b) for a, b in zip(path, path[1:]))
    return {"path": list(path_ids), "legal": True, "illegal_steps": [],
            "objective": q_sum + pool.lam * e_sum, "q_sum": q_sum, "e_sum": e_sum,
            "fact_fail_ids": [c.id for c in path if c.fact_fail],
            "pending_ids": [c.id for c in path if c.pending] + [f"{a.id}->{b.id}" for a, b in zip(path, path[1:])
                                                                if (a.id, b.id) in pool.blocked and (a.id, b.id) not in
                                                                {k for k, v in pool.edges.items() if pool.e_min is not None and v < pool.e_min}],
            "qualified": all(node_qualified(pool, c) for c in path) and all((a.id, b.id) not in pool.blocked
                                                                             for a, b in zip(path, path[1:]))}


# ---------------------------------------------------------------- strategies
def select_independent(pool: Pool, allowed):
    path = []
    for cands in allowed:
        best = None
        for c in cands:
            if best is None or c.q > best.q + EPS:
                best = c
        path.append(best)
    return path, {"node_units": sum(len(c) for c in allowed), "edge_units": 0}


def select_greedy(pool: Pool, allowed, step=is_legal_step):
    path, edge_units = [], 0
    for i, cands in enumerate(allowed):
        best, best_val = None, None
        for c in cands:
            if i == 0:
                val = c.q
            else:
                if not step(path[-1], c):
                    continue
                val = c.q + pool.lam * edge_score(pool, path[-1], c)
                edge_units += 1
            if best_val is None or val > best_val + EPS:
                best, best_val = c, val
        if best is None:
            return None, {"node_units": sum(len(c) for c in allowed), "edge_units": edge_units,
                          "dead_end_at_position": i + 1}
        path.append(best)
    return path, {"node_units": sum(len(c) for c in allowed), "edge_units": edge_units}


def select_dp(pool: Pool, allowed, step=is_legal_step):
    # best[c.id] = (score, index_tuple, path)
    best = {c.id: (c.q, (c.index,), [c]) for c in allowed[0]}
    edge_units = 0
    for cands in allowed[1:]:
        nxt = {}
        for c in cands:
            cb = None
            for prev_id, (s, key, path) in best.items():
                prev = pool.by_id[prev_id]
                if not step(prev, c):
                    continue
                edge_units += 1
                score = s + c.q + pool.lam * edge_score(pool, prev, c)
                k = key + (c.index,)
                if cb is None or _better(score, k, cb[0], cb[1]):
                    cb = (score, k, path + [c])
            if cb is not None:
                nxt[c.id] = cb
        best = nxt
        if not best:
            return None, {"node_units": sum(len(c) for c in allowed), "edge_units": edge_units}
    winner = None
    for s, k, path in best.values():
        if winner is None or _better(s, k, winner[0], winner[1]):
            winner = (s, k, path)
    return winner[2], {"node_units": sum(len(c) for c in allowed), "edge_units": edge_units}


def brute_force(pool: Pool, allowed, limit=200_000, step=is_legal_step):
    total = 1
    for cands in allowed:
        total *= len(cands)
    if total > limit:
        raise PoolError(f"{total} combinations exceeds brute-force limit {limit}")
    ranked = []
    for combo in itertools.product(*allowed):
        if all(step(a, b) for a, b in zip(combo, combo[1:])):
            r = evaluate_path(pool, [c.id for c in combo])
            ranked.append((r["objective"], tuple(c.index for c in combo), r))
    ranked.sort(key=lambda t: (-t[0], t[1]))
    # Collapse float noise so that EPS-ties are ordered by index tuple, like dp.
    i = 0
    out = []
    while i < len(ranked):
        j = i
        while j + 1 < len(ranked) and abs(ranked[j + 1][0] - ranked[i][0]) <= EPS:
            j += 1
        out.extend(sorted(ranked[i:j + 1], key=lambda t: t[1]))
        i = j + 1
    return [r for _, _, r in out], total


# ---------------------------------------------------------------- report
def run(pool: Pool, apply_fact_constraints=False, reference_paths=None, verify=True) -> dict:
    """Run every strategy on one frozen pool and report them side by side."""
    allowed = eligible(pool, apply_fact_constraints)
    report = {
        "pool_id": pool.pool_id,
        "pool_kind": pool.kind,
        "objective": "sum(q) + lambda*sum(e) over adjacent positions; optimal only for this objective",
        "lambda": pool.lam,
        "apply_fact_constraints": apply_fact_constraints,
        "positions": pool.n_positions,
        "candidates_per_position": [len(c) for c in pool.positions],
        "eligible_per_position": [len(c) for c in allowed],
        "notes": [],
    }
    for i, cands in enumerate(allowed, start=1):
        if len(cands) == 1:
            report["notes"].append(f"position {i}: only one eligible candidate, no selection room there")
    empty = [i for i, c in enumerate(allowed, start=1) if not c]
    if empty:
        report["status"] = "NO_FEASIBLE_PATH"
        report["notes"].append(f"no eligible candidate at position(s) {empty}; fix generation/inputs, not search")
        return report

    results = {}
    step = step_rule(pool, apply_fact_constraints)
    for name, fn in (("independent", select_independent), ("greedy", select_greedy), ("dp", select_dp)):
        path, units = fn(pool, allowed) if name == "independent" else fn(pool, allowed, step)
        if path is None:
            results[name] = {"path": None, "legal": False, "objective": None, "review_units": units}
            continue
        r = evaluate_path(pool, [c.id for c in path])
        r["review_units"] = units
        results[name] = r
    report["strategies"] = results

    if results["dp"]["path"] is None:
        report["status"] = "NO_FEASIBLE_PATH"
        report["notes"].append("every combination breaks a conditioned_on dependency")
        return report

    report["status"] = "OK"
    if verify:
        ranked, total = brute_force(pool, allowed, step=step)
        report["combinations_total"] = total
        report["combinations_legal"] = len(ranked)
        report["dp_matches_brute_force"] = ranked[0]["path"] == results["dp"]["path"]
        rank_of = {tuple(r["path"]): n for n, r in enumerate(ranked, start=1)}
        for name, r in results.items():
            r["rank_among_legal"] = rank_of.get(tuple(r["path"])) if r.get("path") and r["legal"] else None
        report["top_paths"] = ranked[:5]

    best = results["dp"]["objective"]
    for name in ("independent", "greedy"):
        r = results[name]
        r["gap_to_dp"] = None if r.get("objective") is None else best - r["objective"]
        r["same_path_as_dp"] = r.get("path") == results["dp"]["path"]

    if reference_paths:
        report["reference_paths"] = {name: evaluate_path(pool, ids) for name, ids in reference_paths.items()}
    return report


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Compare independent / greedy / DP selection on a frozen pool.")
    ap.add_argument("pool", help="pool JSON file")
    ap.add_argument("--fact-constraints", action="store_true", help="S03: exclude fact_fail candidates")
    ap.add_argument("--reference", action="append", default=[], metavar="NAME=id1,id2,...",
                    help="score an externally chosen path (e.g. upstream's pick) under the same objective")
    ap.add_argument("--out", help="write the JSON report here instead of stdout")
    args = ap.parse_args(argv)
    refs = {}
    for item in args.reference:
        name, _, ids = item.partition("=")
        refs[name] = [x for x in ids.split(",") if x]
    report = run(load_pool(args.pool), args.fact_constraints, refs or None)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
