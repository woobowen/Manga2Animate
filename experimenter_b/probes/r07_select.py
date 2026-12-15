"""R07: every selection method on one story's pool, with cost and quality; generation-budget replay;
whole vs split.  No API or video calls (stored review samples, stored visual scores).

  python -m probes.r07_select --story kick            -> records/R07/<story>/select.json, tables.md

Frozen in plans/R07_freeze.json.  Methods (same qualification rules: m2a_b.scoring):
  first, random (uniform over qualified paths), independent (per-segment J3 best), greedy (J3+J1),
  J2+J1 DP, J3+J1 DP (full review, k=3), DINO (V argmax per segment, prefilter only, 0 calls),
  equal-weight J3+DINO, J3+DINO seam DP, original lazy DP (J3), UA-DP (J3),
  VRLV (main: J3/J1 gates, V ranking, lazy verification) and VRLV-full (same objective, full review).
Quality columns are model references from held-out samples of the same unit (fixed splits A/B):
J3 held-out and J2 held-out S.  DINO V is reported for information only: it cannot validate methods
that rank by V.  Cost: review calls, tokens, rounds (sequential waves) and simulated wall time with
3 concurrent calls and the stored latencies.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics as st
from fractions import Fraction
from pathlib import Path

from m2a_b import lazyverify as LV, replay as RP, scoring as SC, selector, uadp as U
from probes.pools import SPLITS, Pool, code

_FZ = Path(__file__).resolve().parents[1] / "plans/R07_freeze.json"
FREEZE = json.loads(_FZ.read_text(encoding="utf-8")) if _FZ.exists() else None
CONC = 3


def wall(latencies, conc=CONC):
    lat = sorted(latencies, reverse=True)
    return sum(lat[i] for i in range(0, len(lat), conc))


class Study:
    def __init__(self, story):
        self.P = Pool(story)
        self.story = story
        self.vision = json.loads((self.P.dir / "vision.json").read_text(encoding="utf-8"))
        self.V = {c: x["V"] for c, x in self.vision["candidates"].items()}
        self.pre = {c for c, x in self.vision["candidates"].items() if x["prefilter_excluded"]}
        self.u3, self.u2 = self.P.load("J3+J1"), self.P.load("J2+J1")
        self.cands = [c for col in self.P.positions for c in col]

    # ------------------------------------------------------------ cost helpers
    def unit_cost(self, units, uid, ids, escalated=False):
        u = units[uid]
        smp = [u.get(s) for s in ids if u.get(s).requested]
        if escalated:
            smp += list(u.escalation.values())
        return len(smp), sum(s.tokens for s in smp), [s.seconds for s in smp]

    def cost_of(self, units, uids, ids, vd=None, rounds=1):
        calls = tok = 0
        lat = []
        for uid in uids:
            c, t, l = self.unit_cost(units, uid, ids, bool(vd and vd[uid].escalated))
            calls, tok = calls + c, tok + t
            lat += l
        return {"calls": calls, "tokens": tok, "rounds": rounds, "wall_s": round(wall(lat), 1)}

    def all_units(self):
        return self.cands + [SC.edge_key(a, b) for p in range(self.P.n - 1) for a in self.P.positions[p] for b in self.P.positions[p + 1]]

    # ------------------------------------------------------------ VRLV replay
    def vrlv(self, units, ids, nodes_first=True):
        vd_cache, lat_rounds, calls, tok = {}, [], 0, 0

        def verify(us):
            nonlocal calls, tok
            res, lat = {}, []
            for u in us:
                v = SC.verdict(units[u], ids, self.P.required(u))
                vd_cache[u] = v
                c, t, l = self.unit_cost(units, u, ids, v.escalated)
                calls, tok = calls + c, tok + t
                lat += l
                gate = SC.E_MIN if "->" in u else SC.Q_MIN
                res[u] = LV.PENDING if (v.pending or v.value is None) else (LV.FAIL if v.fact_fail or v.value < gate else LV.PASS)
            lat_rounds.append(wall(lat))
            return res
        out = LV.lazy_verify(self.P.positions, self.V, verify, self.pre, nodes_first)
        return out, {"calls": calls, "tokens": tok, "rounds": len(lat_rounds), "wall_s": round(sum(lat_rounds), 1),
                     "units": len(out.order)}

    # ------------------------------------------------------------ methods
    def methods(self, split):
        sel, ref = SPLITS[split]
        vd3, vd2 = self.P.verdicts(self.u3, sel), self.P.verdicts(self.u2, sel)
        g3 = SC.build_graph(self.P.positions, vd3, 1)
        g2 = SC.build_graph(self.P.positions, vd2, 1)
        allu = self.all_units()
        nodes = self.cands
        full3 = self.cost_of(self.u3, allu, sel, vd3)
        full2 = self.cost_of(self.u2, allu, sel, vd2)
        out = {}
        out["first"] = ([col[0] for col in self.P.positions], {"calls": 0, "tokens": 0, "rounds": 0, "wall_s": 0.0})
        pool3 = selector.load_pool(self.P.pool_json(g3, vd3, "R07", ""))
        rep = selector.run(pool3, apply_fact_constraints=True)
        strat = rep.get("strategies", {})
        out["independent (J3)"] = (strat.get("independent", {}).get("path"), self.cost_of(self.u3, nodes, sel, vd3))
        gr = strat.get("greedy", {})
        if gr.get("path"):
            p = gr["path"]
            # Charge *all* outgoing comparisons, including edges rejected by the gate.
            batches = [nodes] + [[SC.edge_key(a, b) for b in self.P.positions[i+1] if g3.node_ok[b]]
                                 for i,a in enumerate(p[:-1])]
            touched = [u for batch in batches for u in batch]
            cost = self.cost_of(self.u3, touched, sel, vd3)
            waves = []
            for batch in batches:
                waves.append([t for u in batch for t in self.unit_cost(self.u3,u,sel)[2]])
                extra = [v.seconds for u in batch if vd3[u].escalated for v in self.u3[u].escalation.values()]
                if extra:
                    waves.append(extra)
            cost.update(rounds=len(waves), wall_s=round(sum(wall(w) for w in waves),1))
            out["greedy (J3+J1)"] = (p, cost)
        out["J2+J1 DP"] = (SC.select(g2)["path"], full2)
        out["J3+J1 DP"] = (SC.select(g3)["path"], full3)
        dino = [max((c for c in col if c not in self.pre), key=lambda c: (self.V[c], -col.index(c)), default=None) for col in self.P.positions]
        out["DINO only"] = (dino if None not in dino else None, {"calls": 0, "tokens": 0, "rounds": 0, "wall_s": 0.0})

        def zpos(vals):
            z = {}
            for col in self.P.positions:
                xs = [float(vals[c]) for c in col if vals.get(c) is not None]
                m, s = (st.mean(xs), st.pstdev(xs)) if xs else (0, 0)
                for c in col:
                    z[c] = 0.0 if not s or vals.get(c) is None else (float(vals[c]) - m) / s
            return z
        zq, zv = zpos(g3.value), zpos(self.V)

        def argmax(node, edge=None, lam=0.0):
            best = None
            for p in itertools.product(*self.P.positions):
                if not g3.qualified(p) or any(c in self.pre for c in p):
                    continue
                sc = sum(node[c] for c in p) + (lam * sum(edge[SC.edge_key(a, b)] for a, b in zip(p, p[1:])) if edge else 0)
                key = (-round(sc, 12), g3.index_key(p))
                if best is None or key < best[0]:
                    best = (key, list(p))
            return best[1] if best else None
        out["J3+DINO equal"] = (argmax({c: zq[c] + zv[c] for c in self.cands}), full3)
        sdq = st.mean(st.pstdev([float(g3.value[c]) for c in col if g3.value[c] is not None] or [0]) for col in self.P.positions)
        edge = {k: float(v) for k, v in g3.value.items() if "->" in k and v is not None}
        out["J3+DINO seam DP"] = (argmax({c: float(g3.value[c] or 0) + sdq * zv[c] for c in self.cands}, edge, 1.0), full3)
        req = {c: self.P.required(c) for c in self.cands}
        su = self.P.uadp_units(self.u3, sel)
        lz = U.lazy_k(self.P.positions, su, 1, 3, req)
        out["lazy DP (J3)"] = (lz["path"], {k: lz[k] for k in ("calls", "tokens", "rounds")} | {"wall_s": round(lz["wall_s"], 1)})
        sg = FREEZE["uadp"] if FREEZE else {"z": 1.0, "eps": 0.05, "sigma_node": 0.128, "sigma_edge": 0.111}
        ua = U.uadp(self.P.positions, self.P.uadp_units(self.u3, sel), 1, req, sg["sigma_node"], sg["sigma_edge"], z=sg["z"], eps=sg["eps"])
        out["UA-DP (J3)"] = (ua["path"], {k: ua[k] for k in ("calls", "tokens", "rounds")} | {"wall_s": round(ua["wall_s"], 1)})
        vr, vc = self.vrlv(self.u3, sel)
        out["VRLV (main)"] = (vr.path if vr.status == "QUALIFIED" else None, vc)
        ref_path = LV.full_answer(self.P.positions, self.V,
                                  lambda u: LV.PASS if (u in g3.node_ok and g3.node_ok[u]) or (u in g3.edge_ok and g3.edge_ok[u]) else LV.FAIL,
                                  self.pre)
        out["VRLV-full (same objective)"] = (ref_path, full3)
        return out, {"g3": g3, "g2": g2, "vrlv_status": vr.status, "vrlv_order": vr.order, "vrlv_equals_full": vr.path == ref_path}

    def evaluate(self, split):
        sel, ref = SPLITS[split]
        meth, info = self.methods(split)
        h3, h2 = Pool.held_values(self.u3, ref), Pool.held_values(self.u2, ref)
        g3 = info["g3"]

        def S(p, val):
            if not p or any(val.get(u) is None for u in LV.path_units(p)):
                return None
            return round(g3.S(p, val), 2)
        rows = []
        for name, (p, cost) in meth.items():
            rows.append({"method": name, "path": code(p) if p else None, "qualified_J3": bool(p) and g3.qualified(p),
                         "S_select_J3": S(p, g3.value), "S_heldout_J3": S(p, h3), "S_heldout_J2": S(p, h2),
                         "V_sum": round(sum(self.V[c] for c in p), 4) if p else None, **cost})
        quals = [p for p in itertools.product(*self.P.positions) if g3.qualified(p)]
        rnd = {"n_qualified": len(quals),
               "S_heldout_J3": round(st.mean(g3.S(p, h3) for p in quals), 2) if quals else None,
               "S_heldout_J2": round(st.mean(g3.S(p, h2) for p in quals), 2) if quals else None}
        return {"split": split, "rows": rows, "random_qualified": rnd, "vrlv_status": info["vrlv_status"],
                "vrlv_order": info["vrlv_order"], "vrlv_equals_full": info["vrlv_equals_full"]}

    # ------------------------------------------------------------ generation budget (B3) with frozen dev parameters
    def b3(self):
        sel, ref = SPLITS["A"]
        vd = self.P.verdicts(self.u3, sel)
        g = SC.build_graph(self.P.positions, vd, 1)
        pool = RP.FullPool.from_selector_pool(self.P.pool_json(g, vd, "B3", ""), self.P.prices)
        h3, h2 = Pool.held_values(self.u3, ref), Pool.held_values(self.u2, ref)
        fz = FREEZE["adaptive"] if FREEZE else None
        r_hat = fz["r_hat"] if fz else 0.0767
        Q = fz["ei_q_samples"] if fz else [float(x) for x in pool.edges.values()]
        E = fz["ei_e_samples"] if fz else [float(x) for x in pool.edges.values()]
        rel = fz["reliability_dev"] if fz else 0.306
        pols = [RP.FixedK(1), RP.FixedK(2), RP.FixedK(3), RP.Satisfice()]
        pols += [RP.UpperBound(r_hat, b) for b in (1.0, 2.0, 5.0)]
        pols += [RP.ExpectedImprovement(b, Q, E, n_mc=120) for b in (1.0, 2.0, 5.0)]
        eir = RP.ExpectedImprovement(2.0 * rel, Q, E, n_mc=120)
        eir.name = f"ei_b2xR{rel}"
        pols.append(eir)
        orders = list(RP.all_orders(pool))
        res = {}
        for pol in pols:
            rows = [RP.run_order(pool, o, pol) for o in orders]
            passed = [r for r in rows if r["qualified"]]
            ev = lambda p, val: None if any(val.get(u) is None for u in LV.path_units(p)) else g.S(p, val)
            res[pol.name] = {"mean_spent": round(st.mean(r["spent"] for r in rows), 4),
                             "mean_generated": round(st.mean(r["n_generated"] for r in rows), 3),
                             "qualified_rate": round(st.mean(r["qualified"] for r in rows), 3),
                             "qualified_orders": len(passed),
                             "S_select": round(st.mean(r["S"] for r in passed), 2) if passed else None,
                             "S_heldout_J3": round(st.mean(ev(r["path"], h3) for r in passed), 2) if passed else None,
                             "S_heldout_J2": round(st.mean(ev(r["path"], h2) for r in passed), 2) if passed else None,
                             "including_fallback": {
                             "S_heldout_J3": round(st.mean(ev(r["path"], h3) for r in rows), 2),
                             "S_heldout_J2": round(st.mean(ev(r["path"], h2) for r in rows), 2)}}
        # main selector at a fixed generation budget: VRLV on every revealed subset of K per position
        for K in (1, 2, 3):
            vals3, vals2, calls = [], [], []
            for keep in itertools.product(*[list(itertools.combinations(col, K)) for col in self.P.positions]):
                sub = [list(x) for x in keep]
                score = {c: self.V[c] for col in sub for c in col}
                out = LV.lazy_verify(sub, score, lambda us: {u: (LV.PASS if (g.node_ok.get(u) or g.edge_ok.get(u)) else LV.FAIL) for u in us},
                                     self.pre & set(score))
                if out.status == "QUALIFIED":
                    vals3.append(g.S(out.path, h3))
                    vals2.append(g.S(out.path, h2))
                calls.append(self.cost_of(self.u3, out.order, sel, vd)["calls"])
            res[f"VRLV at K={K}"] = {"mean_spent": round(K * sum(self.P.prices), 4), "mean_generated": K * self.P.n,
                                     "qualified_rate": round(len(vals3) / len(calls), 3),
                                     "S_heldout_J3": round(st.mean(vals3), 2) if vals3 else None,
                                     "S_heldout_J2": round(st.mean(vals2), 2) if vals2 else None,
                                     "mean_review_calls": round(st.mean(calls), 2)}
        return {"orders": len(orders), "frozen": {"r_hat": r_hat, "reliability_dev": rel}, "policies": res}

    # ------------------------------------------------------------ whole vs split (B4)
    def b4(self, cached=None):
        sel, ref = SPLITS["A"]
        uw3 = self.P.load("J3+J1", include_whole=True)
        uw2 = self.P.load("J2+J1", include_whole=True)
        wholes = sorted(self.P.wholes())
        if not wholes or not any(u.startswith(wholes[0]) for u in uw3):
            return None
        vd = SC.verdicts(uw3, lambda u: sel, self.P.required)
        h3, h2 = Pool.held_values(uw3, ref), Pool.held_values(uw2, ref)
        norm = self.P.n + (self.P.n - 1)

        def whole_units(w):
            return [f"{w}w{s}" for s in range(1, self.P.n + 1)] + [f"{w}w{s}->{w}w{s + 1}" for s in range(1, self.P.n)]

        def ok(w):
            for u in whole_units(w):
                v = vd[u]
                gate = SC.E_MIN if "->" in u else SC.Q_MIN
                if v.pending or v.value is None or v.fact_fail or v.value < gate:
                    return False
            return True

        def S(w, val):
            vals = [val.get(u) for u in whole_units(w)]
            return None if any(v is None for v in vals) else round(float(100 * sum(vals) / norm), 2)
        Vw = {w: self.vision["whole"][w]["patch"]["score"] for w in wholes}
        pick = max(wholes, key=lambda w: (ok(w), Vw[w], -wholes.index(w)))
        rows = [{"system": "whole K=1 (c1)", "cost": self.P.whole_price, "qualified": ok(wholes[0]),
                 "S_heldout_J3": S(wholes[0], h3), "S_heldout_J2": S(wholes[0], h2)},
                {"system": f"whole K=2 (gates + V picks {pick})", "cost": 2 * self.P.whole_price, "qualified": ok(pick),
                 "S_heldout_J3": S(pick, h3), "S_heldout_J2": S(pick, h2)}]
        b3 = (cached or self.b3())["policies"]
        for K in (1, 2, 3):
            r = b3[f"VRLV at K={K}"]
            rows.append({"system": f"split K={K} + VRLV", "cost": r["mean_spent"], "qualified": r["qualified_rate"],
                         "S_heldout_J3": r["S_heldout_J3"], "S_heldout_J2": r["S_heldout_J2"]})
        return {"rows": rows, "whole_V": Vw}


def md(story, res):
    out = [f"## {story}\n"]
    for split, blk in res["methods"].items():
        out += [f"### 选片方法（划分 {split}；VRLV 与同目标全量一致：{blk['vrlv_equals_full']}；合格路径 {blk['random_qualified']['n_qualified']} 条，"
                f"随机挑合格路径的留出 S：J3 {blk['random_qualified']['S_heldout_J3']}，J2 {blk['random_qualified']['S_heldout_J2']}）\n",
                "| 方法 | 路径 | J3 合格 | 选片用 J3 S | J3 留出 S | J2 留出 S | ΣV | 调用 | token | 轮数 | 模拟耗时 秒 |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in blk["rows"]:
            out.append(f"| {r['method']} | {r['path'] or '无合格'} | {'是' if r['qualified_J3'] else '否'} | {r['S_select_J3']} | {r['S_heldout_J3']} | "
                       f"{r['S_heldout_J2']} | {r['V_sum']} | {r['calls']} | {r['tokens']} | {r['rounds']} | {r['wall_s']} |")
        out.append("")
    out += ["### 生成预算回放（决策：J3+J1 的 s1–s3；评价：s4–s5 留出；参数为开发集冻结值，分数只计合格结果，费用含所有尝试）\n",
            "| 策略 | 平均费用 元 | 平均生成条数 | 合格率 | 选片用 S | J3 留出 S | J2 留出 S | 平均评审调用 |", "|---|---|---|---|---|---|---|---|"]
    for n, r in res["b3"]["policies"].items():
        out.append(f"| {n} | {r['mean_spent']} | {r['mean_generated']} | {r['qualified_rate']} | {r.get('S_select', '—')} | "
                   f"{r['S_heldout_J3']} | {r['S_heldout_J2']} | {r.get('mean_review_calls', '—')} |")
    if res.get("b4"):
        out += ["\n### 整段与拆段（相近预算）\n", "| 方案 | 视频费 元 | 合格 | J3 留出 S | J2 留出 S |", "|---|---|---|---|---|"]
        for r in res["b4"]["rows"]:
            out.append(f"| {r['system']} | {r['cost']} | {r['qualified']} | {r['S_heldout_J3']} | {r['S_heldout_J2']} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--story", required=True)
    args = ap.parse_args()
    s = Study(args.story)
    budget = s.b3()
    res = {"story": args.story, "methods": {sp: s.evaluate(sp) for sp in SPLITS}, "b3": budget, "b4": s.b4(budget)}
    (s.P.dir / "select.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=SC.to_jsonable) + "\n", encoding="utf-8")
    (s.P.dir / "tables.md").write_text(md(args.story, res), encoding="utf-8")
    print(md(args.story, res))


if __name__ == "__main__":
    main()
