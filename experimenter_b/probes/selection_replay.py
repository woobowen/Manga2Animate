"""Offline selection probe. Run from experimenter_b with python -m probes.selection_replay.

An edge query reveals a cached score. Counts model possible review demand,
not network requests, elapsed review time, or video quality.
"""
import argparse
import json
import math
import random
from dataclasses import replace
from statistics import mean, median
from time import perf_counter_ns

from m2a_b import selector


def lazy_dp(pool, allowed):
    """Reveal unknown edges on the optimistic winner, then rerun the existing DP."""
    upper = {}
    for left, right in zip(allowed, allowed[1:]):
        for a in left:
            for b in right:
                if selector.is_legal_step(a, b):
                    upper[a.id, b.id] = 1.0

    optimistic = replace(pool, edges=upper)
    seen = set()
    rounds = 0
    while True:
        path, _ = selector.select_dp(optimistic, allowed)
        if path is None or pool.lam == 0:
            break
        pairs = [(a, b) for a, b in zip(path, path[1:]) if (a.id, b.id) not in seen]
        if not pairs:
            break
        rounds += 1
        for a, b in pairs:
            upper[a.id, b.id] = selector.edge_score(pool, a, b)
            seen.add((a.id, b.id))
    return path, {"node_units": sum(map(len, allowed)), "edge_units": len(seen), "rounds": rounds}


def replay(pool, facts=False):
    # Validate the frozen score file outside the timed region. No estimates
    # from the hidden scores are used to initialize the optimistic bounds.
    if not math.isfinite(pool.lam) or any(not math.isfinite(c.q) for c in pool.by_id.values()):
        raise selector.PoolError("finite lambda and q required")
    if any(not 0 <= score <= 1 for score in pool.edges.values()):
        raise selector.PoolError("edge scores must lie in [0, 1]")
    allowed = selector.eligible(pool, facts)
    results = {}
    for name, choose in (("independent", selector.select_independent),
                         ("greedy", selector.select_greedy),
                         ("dp", selector.select_dp), ("lazy", lazy_dp)):
        start = perf_counter_ns()
        if all(allowed):
            path, units = choose(pool, allowed)
        else:
            path, units = None, {"node_units": 0, "edge_units": 0}
        micros = (perf_counter_ns() - start) / 1000
        ids = [c.id for c in path] if path else None
        results[name] = {"path": ids, "search_us": micros, **units}
        if not ids:
            results[name]["legal"] = False
        else:
            # Common post-hoc audit, excluded from selection cost.
            audit = selector.evaluate_path(pool, ids)
            results[name].update(legal=audit["legal"], objective=audit["objective"])
    if results["lazy"]["path"] != results["dp"]["path"]:
        raise AssertionError(f"lazy/full mismatch in {pool.pool_id}: {results}")
    return results


def synthetic():
    from tests.test_selector import make_pool

    for n, k in [(3, 2), (3, 3), (6, 2), (12, 3)]:
        rng = random.Random(20261212)
        runs = [replay(selector.load_pool(make_pool(n, k, rng, grid=10))) for _ in range(200)]
        print(json.dumps({
            "kind": "CONSTRUCTED_TEST_DATA_NOT_RESULT",
            "N": n, "K": k, "pools": len(runs),
            "matches": sum(r["lazy"]["path"] == r["dp"]["path"] for r in runs),
            "full_edges": (n - 1) * k * k,
            "mean_lazy_edges": mean(r["lazy"]["edge_units"] for r in runs),
            "mean_rounds": mean(r["lazy"]["rounds"] for r in runs),
            "median_search_us": {
                name: round(median(r[name]["search_us"] for r in runs), 2) for name in runs[0]
            },
        }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", nargs="?", help="frozen pool JSON, omit for synthetic checks")
    parser.add_argument("--fact-constraints", action="store_true")
    args = parser.parse_args()
    if args.pool:
        source = selector.load_pool(args.pool)
        print(json.dumps({"pool_id": source.pool_id, "kind": source.kind,
                          "fact_constraints": args.fact_constraints,
                          "replay": replay(source, args.fact_constraints)}, indent=2))
    elif args.fact_constraints:
        parser.error("--fact-constraints needs a pool file")
    else:
        synthetic()
