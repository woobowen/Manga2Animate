"""R06: adaptive generation replay (B3) and whole vs split (B4) on the real Love Hina pool.

Run from experimenter_b/ after r04_score_pool and r05_selection:
    python3 -m probes.r06_adaptive

No model or video calls.  Scores used for decisions: mean of review samples s1-s3
(main setting).  Scores used for evaluation: mean of held-out samples s4-s5 (a model
reference, NOT human truth).  Love Hina is the development story, so every number
here is in-sample; parameters chosen here are frozen before the holdout stories.

Outputs: records/R06/*.json, records/R06/tables.md, records/R06/assets/*.svg
"""

from __future__ import annotations

import itertools
import json
import statistics as st
from pathlib import Path

from m2a_b import replay as R, scoring as SC, svgplot
from probes import w02_data as W

B = W.B
OUT = B / "records/R061"
STORY = W.STORY
PRICES, WHOLE_PRICE = W.PRICES, W.WHOLE_PRICE
LAM, NORM = W.LAM, 5


def S(j):
    return float(100 * j / NORM)


def build_pool(units, ids, prices=PRICES):
    """Replay pool from the shared scoring rules (exact values, pending flags, escalation)."""
    vd = W.verdicts(units, ids)
    g = SC.build_graph(W.POSITIONS, vd, W.LAM)
    return R.FullPool.from_selector_pool(W.pool_json(g, vd, "W02", ""), prices), g


def eval_path(path, ev):
    vals = [ev[c] for c in path] + [ev[f"{a}->{b}"] for a, b in zip(path, path[1:])]
    if any(v is None for v in vals):
        return None                        # no valid held-out sample: reported, never scored as 0
    return S(sum(ev[c] for c in path) + LAM * sum(ev[f"{a}->{b}"] for a, b in zip(path, path[1:])))


# ---------------------------------------------------------------- r estimate (plan §4)

def estimate_r(pool):
    ratios_by_pos = {p: [] for p in range(pool.n)}
    subsets = [list(itertools.chain.from_iterable(itertools.combinations(col, k) for k in (1, 2))) for col in pool.positions]
    for combo in itertools.product(*subsets):
        revealed = [list(x) for x in combo]
        cur, path = R.best_path(pool, revealed, qualified_only=True)
        if path is None:
            continue
        for p in range(pool.n):
            rest = [c for c in pool.positions[p] if c not in revealed[p]]
            if not rest:
                continue
            u, _ = R._gain_upper(pool, revealed, p)
            if u <= 1e-9:
                continue
            gains = []
            for c in rest:
                rv = [r[:] for r in revealed]
                rv[p].append(c)
                new, _ = R.best_path(pool, rv, qualified_only=True)
                gains.append(max(0.0, (new or 0) - cur) / u)
            ratios_by_pos[p].append(st.mean(gains))
    per_pos = {p: (round(st.mean(v), 4) if v else None) for p, v in ratios_by_pos.items()}
    vals = [v for v in per_pos.values() if v is not None]
    return (round(st.mean(vals), 4) if vals else 0.0), per_pos, {p: len(v) for p, v in ratios_by_pos.items()}


# ---------------------------------------------------------------- time model (measured medians, W02)

UPLOAD_S, GEN_S, REVIEW_S, SAMPLES = 67.0, 124.0, 16.0, 3     # per task upload (this link), generation, one review call


def est_minutes(policy_name, steps, n=3, conc=3):
    """Wall-clock estimate: rounds of (sequential uploads + one generation + reviews of new units).
    Fixed-K policies submit in waves of n tasks; adaptive policies add one task per decision round."""
    counts = [1] * n
    rounds = [list(range(n))]
    if policy_name.startswith("fixed_k"):
        k = int(policy_name[-1])
        rounds += [list(range(n)) for _ in range(k - 1)]
    else:
        rounds += [[p] for p in steps]
    total, counts = 0.0, [0] * n
    for rnd in rounds:
        new_units = 0
        for p in rnd:
            counts[p] += 1
            new_units += 1 + (counts[p - 1] if p > 0 else 0) + (counts[p + 1] if p + 1 < n else 0)
        calls = SAMPLES * new_units
        total += len(rnd) * UPLOAD_S + GEN_S + -(-calls // conc) * REVIEW_S
    return round(total / 60, 1)


# ---------------------------------------------------------------- B3

def b3(pool, ev):
    r_hat, r_pos, r_n = estimate_r(pool)
    Q = [c.q for col in pool.positions for c in col]
    E = list(pool.edges.values())
    policies = [R.FixedK(1), R.FixedK(2), R.FixedK(3), R.Satisfice(), R.LowestQ(), R.MiddleFirst()]
    policies += [R.UpperBound(r_hat, b) for b in (0.5, 1.0, 2.0, 5.0)]
    policies += [R.ExpectedImprovement(b, Q, E, n_mc=120) for b in (0.5, 1.0, 2.0, 5.0)]
    orders = list(R.all_orders(pool))
    res = {}
    for pol in policies:
        rows = [R.run_order(pool, o, pol) for o in orders]
        for r in rows:
            r["S_eval"] = round(eval_path(r["path"], ev), 3)
            r["est_min"] = est_minutes(pol.name, r["steps"])
        summ = R.summarize(rows)
        summ["mean_S_eval"] = round(st.mean(r["S_eval"] for r in rows), 3)
        summ["p10_S_eval"] = sorted(r["S_eval"] for r in rows)[int(0.1 * (len(rows) - 1))]
        summ["status"] = {s: sum(r["status"] == s for r in rows) for s in ("QUALIFIED", "PENDING_REVIEW", "NO_QUALIFIED")}
        summ["est_minutes"] = round(st.mean(r["est_min"] for r in rows), 1)
        if pol.name.startswith("fixed_k"):          # fixed K is submitted in K waves, not one task per round
            summ["mean_rounds"] = float(pol.name[-1])
        summ["unused_seconds_share"] = round(st.mean(1 - 15.0 / sum(
            (4 if p < 2 else 7) * (1 + r["steps"].count(p)) for p in range(3)) for r in rows), 3)
        res[pol.name] = summ
    return {"r_hat": r_hat, "r_by_position": r_pos, "r_samples": r_n, "orders": len(orders), "policies": res}


# ---------------------------------------------------------------- B4

def whole_scores(units, ids):
    out = {}
    vd = W.verdicts(units, ids)
    for vid in ("D01c1", "D01c2"):
        q = [vd[f"{vid}w{s}"] for s in (1, 2, 3)]
        e = [vd[f"{vid}w{s}->{vid}w{s + 1}"] for s in (1, 2)]
        ok = all(x.value is not None for x in q + e)
        out[vid] = {"S": S(sum(x.value for x in q) + LAM * sum(x.value for x in e)) if ok else None,
                    "q": [x.fval for x in q], "e": [x.fval for x in e], "n_valid": [x.n_valid for x in q + e],
                    "fact_fail": any(x.fact_fail for x in q), "pending": any(x.pending for x in q + e)}
    return out


def b4(whole_units, pool_main, ev):
    main = whole_scores(whole_units, ["s1", "s2", "s3"])
    held = whole_scores(whole_units, ["s4", "s5"])
    rows = []
    rows.append({"system": "整段 K=1（D01 c1）", "cost": WHOLE_PRICE, "S_main": main["D01c1"]["S"], "S_eval": held["D01c1"]["S"]})
    pick = max(("D01c1", "D01c2"), key=lambda v: (main[v]["S"], v == "D01c1"))
    rows.append({"system": f"整段 K=2 二选一（选 {pick}）", "cost": 2 * WHOLE_PRICE, "S_main": main[pick]["S"],
                 "S_eval": held[pick]["S"], "pick": pick})
    first = [col[0].id for col in pool_main.positions]
    rows.append({"system": "拆段 K=1（每段第 1 条）", "cost": sum(PRICES), "S_main": pool_main.s_of([c for col in pool_main.positions for c in col if c.id in first]),
                 "S_eval": eval_path(first, ev)})
    sub = []
    for keep in itertools.product(*[list(itertools.combinations(col, 2)) for col in pool_main.positions]):
        revealed = [list(x) for x in keep]
        sq, path = R.best_path(pool_main, revealed, qualified_only=True)
        if path is None:
            sq, path = R.best_path(pool_main, revealed, qualified_only=False)
        sub.append({"S_main": sq, "S_eval": eval_path([c.id for c in path], ev), "path": [c.id for c in path]})
    rows.append({"system": "拆段 K=2（27 个子池均值）", "cost": 2 * sum(PRICES), "S_main": st.mean(x["S_main"] for x in sub),
                 "S_eval": st.mean(x["S_eval"] for x in sub), "S_eval_range": [min(x["S_eval"] for x in sub), max(x["S_eval"] for x in sub)]})
    sq, path = R.best_path(pool_main, pool_main.positions, qualified_only=True)
    if path is None:
        sq, path = R.best_path(pool_main, pool_main.positions, qualified_only=False)
    rows.append({"system": "拆段 K=3 整体 DP", "cost": 3 * sum(PRICES), "S_main": sq, "S_eval": eval_path([c.id for c in path], ev),
                 "path": [c.id for c in path]})
    for r in rows:
        r["S_main"], r["S_eval"], r["cost"] = round(r["S_main"], 2), round(r["S_eval"], 2), round(r["cost"], 4)
    return {"rows": rows, "whole_main": main, "whole_heldout": held, "split_k2_subpools": sub}


def main(reviewers=("J2+J1", "J3+J1")):
    whole_units = W.load("J2+J1", include_whole=True)       # whole clips were only reviewed with J2 / J1-seam
    allmd = []
    for rv in reviewers:
        units = W.load(rv)
        pool, _ = build_pool(units, ["s1", "s2", "s3"])
        ev = W.held_values(units, ["s4", "s5"])
        out = OUT / rv.replace("+", "_")
        out.mkdir(parents=True, exist_ok=True)
        b3r = b3(pool, ev)
        b4r = b4(whole_units, pool, ev) if rv == "J2+J1" else None
        (out / "b3.json").write_text(json.dumps(b3r, ensure_ascii=False, indent=1, default=SC.to_jsonable) + "\n", encoding="utf-8")
        md = [f"### B3 自适应补生成回放（{rv}；216 种揭示顺序；决策用 s1–s3，评价用留出 s4–s5；r̂={b3r['r_hat']}）\n",
              "| 策略 | 平均费用 元 | P10/P90 费用 | 平均生成条数 | 合格率 | 待核/无合格 | S（选片 3 次） | S（留出 2 次） | P10 留出 S | 未用秒数占比 | 平均轮数 | 估计耗时 分 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for n, s_ in b3r["policies"].items():
            md.append(f"| {n} | {s_['mean_spent']} | {s_['p10_spent']}/{s_['p90_spent']} | {s_['mean_generated']} | {s_['qualified_rate']} | "
                      f"{s_['status']['PENDING_REVIEW']}/{s_['status']['NO_QUALIFIED']} | {s_['mean_S']} | {s_['mean_S_eval']} | {s_['p10_S_eval']} | "
                      f"{s_['unused_seconds_share']} | {s_['mean_rounds']} | {s_['est_minutes']} |")
        if b4r:
            (out / "b4.json").write_text(json.dumps(b4r, ensure_ascii=False, indent=1, default=SC.to_jsonable) + "\n", encoding="utf-8")
            md += ["\n### B4 整段与拆段（J2+J1；留出 2 次为模型参照，不是人工真值）\n",
                   "| 方案 | 视频费 元 | S（选片 3 次） | S（留出 2 次） | 说明 |", "|---|---|---|---|---|"]
            for r in b4r["rows"]:
                extra = r.get("path") or r.get("pick") or (f"范围 {r['S_eval_range'][0]:.1f}–{r['S_eval_range'][1]:.1f}" if r.get("S_eval_range") else "")
                md.append(f"| {r['system']} | {r['cost']} | {r['S_main']} | {r['S_eval']} | {extra} |")
        allmd.append("\n".join(md))
        print(allmd[-1], flush=True)
    (OUT / "adaptive_tables.md").write_text("\n\n".join(allmd) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
