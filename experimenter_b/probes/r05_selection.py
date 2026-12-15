"""Fixed-pool selection (B1), review budget (B2) and vote-count study on the real Love Hina pool.

R06.1 version: every entry point uses m2a_b.scoring (exact scores, one tie rule, one
qualification graph with pending / missing handling).  The Phase-2 outputs in records/R05
were produced by commit d2db4c4 and are kept as history; this script writes records/R061/.

Run from experimenter_b/:  python3 -m probes.r05_selection [--reviewer J2+J1 J3+S2 J3+J1 J2+S2]

No model calls: everything replays stored samples.  Leakage rule: a strategy that selects
with some samples of a unit is evaluated with the *other* fixed samples of that unit (held out),
which is still the same model family -- a model reference, NOT human truth.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import statistics as st
from fractions import Fraction
from pathlib import Path

from m2a_b import scoring as SC, selector, uadp as U
from probes import w02_data as W

OUT = W.B / "records/R061"
SIGMA_NODE, SIGMA_EDGE = 0.059, 0.123  # within-unit SD measured in phase 1 (R02): independent of this pool
NEAR = 1.0                             # near tie: within 1 standard error of a path score (see se_path)


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=SC.to_jsonable) + "\n", encoding="utf-8")


def se_path(units, ids, n_pos=3):
    """Standard error of a path score J from the within-unit SD of the selection samples (k per unit)."""
    def wvar(kind):
        vs = []
        for u in units.values():
            if u.kind == kind:
                v = [float(u.get(s).value) for s in ids if u.get(s).value is not None]
                if len(v) >= 2:
                    vs.append(st.variance(v))
        return st.mean(vs) if vs else 0.0
    k = len(ids)
    return math.sqrt(n_pos * wvar("node") / k + (n_pos - 1) * W.LAM ** 2 * wvar("edge") / k)


# ---------------------------------------------------------------- B1: fixed pool, 3 selection samples

def b1(units, split):
    sel_ids, ref_ids = W.SPLITS[split]
    vd = W.verdicts(units, sel_ids)
    g = SC.build_graph(W.POSITIONS, vd, W.LAM)
    ref = W.held_values(units, ref_ids)
    pool = W.pool_json(g, vd, f"W02_lovehina_split3x3_{split}", f"selection samples {sel_ids}; exact values")
    rep = selector.run(selector.load_pool(pool), apply_fact_constraints=True)
    best = SC.select(g)
    se = se_path(units, sel_ids)
    near = Fraction(NEAR * se).limit_denominator(10 ** 6)
    ranked = SC.rank_paths(g)
    near_set = [r[2] for r in ranked if ranked and ranked[0][0] - r[0] <= near]
    paths = {"first": [c[0] for c in W.POSITIONS]}
    for name in ("independent", "greedy", "dp"):
        paths[name] = (rep.get("strategies") or {}).get(name, {}).get("path")
    table = []
    for name, p in paths.items():
        if not p:
            table.append({"method": name, "path": None})
            continue
        table.append({"method": name, "path": p, "code": W.code(p), "qualified": g.qualified(p),
                      "S_select": g.S(p), "S_heldout": g.S(p, ref),
                      "pending": g.pending_items(p), "failures": g.real_failures(p),
                      "position_agreement_with_dp": SC.position_agreement(p, paths["dp"])})
    rnd = SC.random_reference(g, ref)
    return {"split": split, "select_ids": sel_ids, "heldout_ids": ref_ids, "pool": pool,
            "status": best["status"], "n_qualified": best["n_qualified"], "exact_ties_top": best.get("exact_ties"),
            "se_path_J": se, "near_ties_1se": len(near_set), "near_tie_paths": [W.code(p) for p in near_set],
            "dp_matches_scoring_select": paths["dp"] == best["path"],
            "pending_units": [c for c, s in g.node_state.items() if s == "PENDING"] + [k for k, s in g.edge_state.items() if s == "PENDING"],
            "escalated": [c for c in vd if vd[c].escalated],
            "methods": table, "random_qualified": rnd,
            "all_paths": [{"code": W.code(p), "qualified": g.qualified(p), "S_select": g.S(p), "S_heldout": g.S(p, ref)}
                          for p in itertools.product(*W.POSITIONS)]}


# ---------------------------------------------------------------- votes study

def votes_study(units, reps, rng):
    base = ["s1", "s2", "s3", "s4", "s5"]
    groups = {"node": {}, "edge": {}}
    for uid, u in units.items():
        vals = [u.get(s).value for s in base if u.get(s).value is not None]
        slot = uid[:2] if u.kind == "node" else uid.split("->")[0][:2]
        groups[u.kind].setdefault(slot, []).append(vals)
    out = {"variance": {k: SC.variance_components(v, n_per_unit=5) for k, v in groups.items()},
           "missing_samples": {uid: [s for s in base if u.get(s).value is None] for uid, u in units.items()
                               if any(u.get(s).value is None for s in base)}}
    sel = {}
    for k in (1, 2):
        same = agree = both_q = 0
        for _ in range(reps):
            split = {uid: rng.sample(base, len(base)) for uid in units}
            ga = SC.build_graph(W.POSITIONS, SC.verdicts(units, lambda u: split[u][:k], W.required), W.LAM)
            gb = SC.build_graph(W.POSITIONS, SC.verdicts(units, lambda u: split[u][k:2 * k], W.required), W.LAM)
            a, b = SC.select(ga), SC.select(gb)
            if a["status"] == b["status"] == "QUALIFIED":
                both_q += 1
                same += a["path"] == b["path"]
                agree += SC.position_agreement(a["path"], b["path"])
        sel[k] = {"both_qualified": round(both_q / reps, 3),
                  "same_path": round(same / max(1, both_q), 3), "position_agreement": round(agree / max(1, both_q), 3),
                  "chance_same_path_uniform27": round(1 / 27, 3), "chance_position_agreement": round(1 / 3, 3)}
    out["two_disjoint_pools"] = sel
    return out


# ---------------------------------------------------------------- B2: review budget strategies

def strategies():
    req = {c: W.required(c) for col in W.POSITIONS for c in col}
    return req, {
        "first（不评审）": None,
        "full_k1": lambda u: U.full_k(W.POSITIONS, u, W.LAM, 1, req),
        "full_k2": lambda u: U.full_k(W.POSITIONS, u, W.LAM, 2, req),
        "full_k3（主实验）": lambda u: U.full_k(W.POSITIONS, u, W.LAM, 3, req),
        "lazy_k1（原按需DP）": lambda u: U.lazy_k(W.POSITIONS, u, W.LAM, 1, req),
        "lazy_k3（原按需DP）": lambda u: U.lazy_k(W.POSITIONS, u, W.LAM, 3, req),
        "uadp z1 ε0.05": lambda u: U.uadp(W.POSITIONS, u, W.LAM, req, SIGMA_NODE, SIGMA_EDGE, z=1.0, eps=0.05),
        "uadp z1 ε0.3": lambda u: U.uadp(W.POSITIONS, u, W.LAM, req, SIGMA_NODE, SIGMA_EDGE, z=1.0, eps=0.3),
        "uadp z0.5 ε0.3": lambda u: U.uadp(W.POSITIONS, u, W.LAM, req, SIGMA_NODE, SIGMA_EDGE, z=0.5, eps=0.3),
    }


def b2(units):
    _, strat = strategies()
    out = {}
    for split, (sel_ids, ref_ids) in W.SPLITS.items():
        ref = W.held_values(units, ref_ids)
        g_ref = SC.build_graph(W.POSITIONS, W.verdicts(units, sel_ids), W.LAM)
        rnd = SC.random_reference(g_ref, ref, qualified_only=False)
        ref_best = max(itertools.product(*W.POSITIONS), key=lambda p: (g_ref.J(p, ref), [-i for i in g_ref.index_key(p)]))
        agg = {}
        orders = list(itertools.permutations(sel_ids))
        for o in orders:
            full3 = U.full_k(W.POSITIONS, W.uadp_units(units, list(o)), W.LAM, 3, strategies()[0])["path"]
            for name, fn in strat.items():
                if fn is None:
                    r = {"path": [col[0] for col in W.POSITIONS], "status": "UNREVIEWED", "calls": 0, "tokens": 0,
                         "rounds": 0, "wall_s": 0.0}
                else:
                    r = fn(W.uadp_units(units, list(o)))
                a = agg.setdefault(name, {"calls": [], "tokens": [], "rounds": [], "wall": [], "S_ref": [], "same3": 0,
                                          "pos3": [], "same_ref_best": 0, "paths": set(), "status": {}})
                a["status"][r["status"]] = a["status"].get(r["status"], 0) + 1
                for key, val in (("calls", r["calls"]), ("tokens", r["tokens"]), ("rounds", r["rounds"]), ("wall", r["wall_s"])):
                    a[key].append(val)
                a["S_ref"].append(g_ref.S(r["path"], ref))
                a["same3"] += r["path"] == full3
                a["pos3"].append(SC.position_agreement(r["path"], full3))
                a["same_ref_best"] += list(r["path"]) == list(ref_best)
                a["paths"].add(W.code(r["path"]))
        blk = {"select": sel_ids, "heldout": ref_ids, "orders": len(orders), "random_all27": rnd,
               "heldout_best_path": W.code(ref_best), "strategies": {}}
        for name, a in agg.items():
            blk["strategies"][name] = {
                "calls": round(st.mean(a["calls"]), 2), "tokens": round(st.mean(a["tokens"])), "rounds": round(st.mean(a["rounds"]), 2),
                "wall_s_sim": round(st.mean(a["wall"]), 1), "S_heldout": round(st.mean(a["S_ref"]), 2),
                "gain_vs_random": round(st.mean(a["S_ref"]) - rnd["mean"], 2),
                "same_path_as_full_k3": round(a["same3"] / len(orders), 3),
                "position_agreement_full_k3": round(st.mean(a["pos3"]), 3),
                "same_path_as_heldout_best": round(a["same_ref_best"] / len(orders), 3),
                "paths": sorted(a["paths"]), "status": a["status"]}
        out[split] = blk
    return out


# ---------------------------------------------------------------- tables

def md_tables(reviewer, b1r, votes, b2r):
    md = [f"## 评审组合 {reviewer}\n"]
    for split, r in b1r.items():
        md += [f"### B1 固定池选片（划分 {split}：选片 {'+'.join(r['select_ids'])}，留出 {'+'.join(r['heldout_ids'])}）\n",
               f"状态 {r['status']}；合格路径 {r['n_qualified']}/27；最高分完全并列 {r['exact_ties_top']} 条；"
               f"1 个标准误（J 的 SE={r['se_path_J']:.3f}）内的近似并列 {r['near_ties_1se']} 条；"
               f"待核 {r['pending_units'] or '无'}；加密复评 {r['escalated'] or '无'}；"
               f"合格路径随机挑的留出 S 均值 {r['random_qualified'].get('mean', float('nan')):.2f}"
               f"（SD {r['random_qualified'].get('sd', float('nan')):.2f}）。\n",
               "| 方法 | 路径 | 合格 | S（选片） | S（留出） | 与 DP 逐位一致 | 待核/失败 |", "|---|---|---|---|---|---|---|"]
        for m in r["methods"]:
            if not m.get("path"):
                md.append(f"| {m['method']} | 无合格路径 | — | — | — | — | — |")
                continue
            md.append(f"| {m['method']} | {m['code']} | {'是' if m['qualified'] else '否'} | {m['S_select']:.2f} | {m['S_heldout']:.2f} | "
                      f"{m['position_agreement_with_dp']:.2f} | {(m['pending'] + m['failures']) or '—'} |")
        md.append("")
    v = votes["variance"]
    md += ["### 评审可靠度（每单元 5 次；合并 = 不分位置，分位置 = 先去掉剧情位置差异）\n",
           "| 单元 | 单元内 SD | 合并：单元间 SD | 合并：3 次可靠度 | 分位置：单元间 SD | 分位置：3 次可靠度 | 分位置：5 次 |",
           "|---|---|---|---|---|---|---|"]
    for kind, name in (("node", "单段 q"), ("edge", "接缝 e")):
        x = v[kind]
        md.append(f"| {name} | {x['within_sd']} | {x['pooled']['between_sd']} | {x['pooled']['reliability_k'][3]} | "
                  f"{x['within_slot']['between_sd']} | {x['within_slot']['reliability_k'][3]} | {x['within_slot']['reliability_k'][5]} |")
    md.append("\n两组互不重叠的 k 次评审各自选片：" + "；".join(
        f"k={k}：两边都有合格路径 {s['both_qualified']}，同路径 {s['same_path']}（均匀随机 {s['chance_same_path_uniform27']}），"
        f"逐位一致 {s['position_agreement']}（随机 {s['chance_position_agreement']}）" for k, s in votes["two_disjoint_pools"].items()))
    if votes["missing_samples"]:
        md.append(f"\n缺失样本（保留为缺失，不补 0、不前移）：{votes['missing_samples']}")
    for split, blk in b2r.items():
        md += [f"\n### B2 评审预算（划分 {split}，选片流 {blk['orders']} 种顺序；留出最优路径 {blk['heldout_best_path']}；"
               f"27 条随机均值 {blk['random_all27']['mean']:.2f}，SD {blk['random_all27']['sd']:.2f}）\n",
               "| 策略 | 调用 | token | 轮数 | 模拟耗时 秒 | 留出 S | 比随机 | 与固定3次同路径 | 逐位一致 | 选中路径 | 状态 |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for n, r in blk["strategies"].items():
            md.append(f"| {n} | {r['calls']} | {r['tokens']} | {r['rounds']} | {r['wall_s_sim']} | {r['S_heldout']} | {r['gain_vs_random']} | "
                      f"{r['same_path_as_full_k3']} | {r['position_agreement_full_k3']} | {','.join(r['paths'])} | "
                      f"{', '.join(f'{k}:{c}' for k, c in r['status'].items())} |")
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviewer", nargs="*", default=list(W.REVIEWERS))
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()
    md = []
    for rv in args.reviewer:
        units = W.load(rv)
        rng = random.Random(args.seed)
        b1r = {s: b1(units, s) for s in W.SPLITS}
        votes = votes_study(units, args.reps, rng)
        b2r = b2(units)
        d = OUT / rv.replace("+", "_")
        dump(d / "b1.json", b1r)
        dump(d / "votes.json", votes)
        dump(d / "b2.json", b2r)
        md.append(md_tables(rv, b1r, votes, b2r))
        print(md[-1], flush=True)
    (OUT / "selection_tables.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
