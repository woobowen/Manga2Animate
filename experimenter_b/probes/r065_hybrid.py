"""R06.5: multi-signal selection, seam interaction and 'when does global DP beat per-segment picking'.

No API or video calls; reads R061 (reviews), R062 (vision), R063 (J4 / L1) records.

Methods (all on the same 3x3 Love Hina pool, same qualification rules from m2a_b.scoring):
  first          first generated candidate per segment (no review)
  J2+J1 DP       frozen main reviewer, global DP
  J3+J1 DP       checklist segment prompt, global DP
  J4+J1 DP       observe-then-compare segment prompt (3 samples u1-u3), global DP
  DINO           per-segment argmax of the ordered patch score V (zero API; no fact filter possible)
  J3+DINO        key-fact filter and pending rule from J3, then per-position sum of the two
                 standardised node scores (equal weights, fixed a priori); seams only act through
                 qualification (pending / e < 0.5): no reward for 'looking like the previous frame'
  J3+DINO+local  as above; additionally a candidate whose L1 local re-review majority says DEFECT
                 loses one standard unit, and order gap < 0 excludes (both rules fixed a priori)
  J3+DINO+seamDP as J3+DINO but with lambda * e (J1 seams) added in a DP: isolates the seam term

Evaluation columns are model references only (held-out samples of the same reviewer families);
human ratings come from the blind questionnaire (left blank).  Selection data and evaluation data
never share samples within a reviewer family.

Seam interaction: two-way ANOVA with replicates on each 3x3 seam matrix (5 samples per cell):
R(a,b) = e(a,b) - row mean - column mean + grand mean; F = MS_int / MS_within (df 4, 9(n-1)).
Simulation (clearly simulated): expected true gain of DP over per-segment picking as a function of
the interaction SD, the node SD and the review noise.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import statistics as st
from fractions import Fraction
from pathlib import Path

from m2a_b import scoring as SC
from probes import w02_data as W

B = W.B
OUT = B / "records/R065"
CANDS = [c for col in W.POSITIONS for c in col]


def dump(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=SC.to_jsonable) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- signals

def vision_signals():
    vj = json.loads((B / "records/R062/vision.json").read_text(encoding="utf-8"))
    cl = vj["configs"]["C2_default"]["clips"]
    ch = vj["characters"]["clips"]
    return {c: {"V": cl[c]["patch"]["score"], "V_cls": cl[c]["cls"]["score"], "order_gap": cl[c]["patch"]["order_gap"],
                "region": ch[c]["person_region_sim"]} for c in CANDS}


def j4_units():
    p = B / "records/R063/j4_rows.json"
    if not p.exists():
        return None
    rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
    out = {}
    for r in rows:
        u = out.setdefault(r["unit"], SC.UnitRecord(r["unit"], "node"))
        s = r["summary"]
        val = SC.exact_value(s) if s else None
        u.samples[r["sample"]] = SC.Sample(r["sample"], val, {k: v["status"] for k, v in (s or {}).get("facts", {}).items()},
                                           (r["compare"]["usage"] or {}).get("total_tokens", 0) + (r["observe"]["usage"] or {}).get("total_tokens", 0),
                                           0.0, "ok" if val is not None else "no_score")
    return out


def local_flags():
    p = B / "records/R063/local_rows.json"
    if not p.exists():
        return None
    rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
    by = {}
    for r in rows:
        by.setdefault((r["unit"], r["window_t"]), []).append((r["summary"] or {}).get("verdict"))
    flag = {c: False for c in CANDS}
    detail = {}
    for (u, t), vs in by.items():
        detail.setdefault(u, []).append({"t": t, "verdicts": vs})
        if sum(v == "DEFECT" for v in vs) * 2 > len(vs):
            flag[u] = True
    return flag, detail


def spec_flags():
    """Post-hoc deterministic spec gate (R06.3): majority of frames-only observations conflict with a script spec."""
    p = B / "records/R063/analysis.json"
    if not p.exists():
        return None
    sr = json.loads(p.read_text(encoding="utf-8")).get("spec_rule", {}).get("originals")
    return {c: bool(sr and sr.get(c, {}).get("flag_majority")) for c in CANDS} if sr else None


def zpos(values):
    """Standardise within each story position (3 candidates)."""
    out = {}
    for col in W.POSITIONS:
        xs = [float(values[c]) for c in col]
        m, s = st.mean(xs), st.pstdev(xs)
        for c in col:
            out[c] = 0.0 if s == 0 else (float(values[c]) - m) / s
    return out


# ---------------------------------------------------------------- methods

def dp_path(g, node, edge=None, lam=0.0, allowed=None):
    """Best qualified path for an arbitrary node score (floats); ties -> index order."""
    best = None
    for p in itertools.product(*g.positions):
        if not g.qualified(p) or (allowed and not all(allowed(c) for c in p)):
            continue
        sc = sum(node[c] for c in p) + lam * sum(edge[f"{a}->{b}"] for a, b in zip(p, p[1:])) if edge else sum(node[c] for c in p)
        key = (-round(sc, 12), g.index_key(p))
        if best is None or key < best[0]:
            best = (key, list(p))
    return best[1] if best else None


def methods(split):
    sel, ref = W.SPLITS[split]
    vis = vision_signals()
    u_j2, u_j3 = W.load("J2+J1"), W.load("J3+J1")
    g2 = SC.build_graph(W.POSITIONS, W.verdicts(u_j2, sel), W.LAM)
    g3 = SC.build_graph(W.POSITIONS, W.verdicts(u_j3, sel), W.LAM)
    out = {"first": [col[0] for col in W.POSITIONS],
           "J2+J1 DP": SC.select(g2)["path"], "J3+J1 DP": SC.select(g3)["path"],
           "DINO": [max(col, key=lambda c: (vis[c]["V"], -col.index(c))) for col in W.POSITIONS]}
    zq, zv = zpos(g3.value), zpos({c: vis[c]["V"] for c in CANDS})
    hyb = {c: zq[c] + zv[c] for c in CANDS}
    out["J3+DINO"] = dp_path(g3, hyb)
    lf = local_flags()
    if lf:
        flag = lf[0]
        hyb2 = {c: hyb[c] - (1.0 if flag[c] else 0.0) for c in CANDS}
        out["J3+DINO+local"] = dp_path(g3, hyb2, allowed=lambda c: vis[c]["order_gap"] >= 0)
    edge = {k: float(v) for k, v in g3.value.items() if "->" in k and v is not None}
    zs = {c: hyb[c] * 0.0 + float(g3.value[c]) for c in CANDS}
    # seam DP on the J3+DINO node score expressed in q units: q_hybrid = q + sd_q * z_V (same scale as e)
    sdq = st.mean(st.pstdev([float(g3.value[c]) for c in col]) for col in W.POSITIONS)
    qh = {c: float(g3.value[c]) + sdq * zv[c] for c in CANDS}
    out["J3+DINO+seamDP"] = dp_path(g3, qh, edge, lam=1.0)
    j4 = j4_units()
    if j4:
        u4 = dict(u_j3)
        u4.update({k: v for k, v in j4.items()})
        vd4 = SC.verdicts(u4, lambda uid: ["u1", "u2", "u3"] if "->" not in uid else sel, W.required)
        g4 = SC.build_graph(W.POSITIONS, vd4, W.LAM)
        out["J4+J1 DP"] = SC.select(g4)["path"]
        z4 = zpos(g4.value)
        out["J4+DINO"] = dp_path(g4, {c: z4[c] + zv[c] for c in CANDS})
        sf = spec_flags()
        if sf:                                   # post-hoc gate, development story only
            out["J4+J1 DP+规格门（事后）"] = dp_path(g4, {c: float(g4.value[c]) for c in CANDS},
                                                {k: float(v) for k, v in g4.value.items() if "->" in k and v is not None}, 1.0,
                                                allowed=lambda c: not sf[c])
            out["J3+J1 DP+规格门（事后）"] = dp_path(g3, {c: float(g3.value[c]) for c in CANDS}, edge, 1.0, allowed=lambda c: not sf[c])
    return out


def evaluate(paths, split):
    sel, ref = W.SPLITS[split]
    refs = {"J2 held-out": W.held_values(W.load("J2+J1"), ref), "J3 held-out": W.held_values(W.load("J3+J1"), ref),
            "J3+S2 held-out": W.held_values(W.load("J3+S2"), ref)}
    g = SC.build_graph(W.POSITIONS, W.verdicts(W.load("J2+J1"), sel), W.LAM)
    rows = []
    for name, p in paths.items():
        r = {"method": name, "path": W.code(p)}
        for rn, rv in refs.items():
            r[rn] = round(g.S(p, rv), 2) if p else None
        r["contains_s1c2"] = bool(p) and "s1c2" in p
        rows.append(r)
    rnd = {rn: round(st.mean(g.S(p, rv) for p in itertools.product(*W.POSITIONS)), 2) for rn, rv in refs.items()}
    return rows, rnd


# ---------------------------------------------------------------- seam interaction

def betainc(a, b, x):
    """Regularised incomplete beta I_x(a, b) (continued fraction, Numerical Recipes)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    front = math.exp(lbeta)

    def cf(a, b, x):
        tiny = 1e-30
        c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
        d = 1 / (d if abs(d) > tiny else tiny)
        h = d
        for m in range(1, 300):
            m2 = 2 * m
            aa = m * (b - m) * x / ((a + m2 - 1) * (a + m2))
            d = 1 + aa * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + aa / c if abs(1 + aa / c) > tiny else tiny
            h *= d * c
            aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1))
            d = 1 + aa * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + aa / c if abs(1 + aa / c) > tiny else tiny
            de = d * c
            h *= de
            if abs(de - 1) < 1e-12:
                break
        return h
    if x < (a + 1) / (a + b + 2):
        return front * cf(a, b, x) / a
    return 1 - math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + b * math.log(1 - x) + a * math.log(x)) * cf(b, a, 1 - x) / b


def f_sf(F, d1, d2):
    return 1 - betainc(d1 / 2, d2 / 2, d1 * F / (d1 * F + d2)) if F > 0 else 1.0


def interaction(units, ids=("s1", "s2", "s3", "s4", "s5")):
    out = {}
    for p in (0, 1):
        L, Rr = W.POSITIONS[p], W.POSITIONS[p + 1]
        cells = {(a, b): [float(units[f"{a}->{b}"].get(s).value) for s in ids if units[f"{a}->{b}"].get(s).value is not None]
                 for a in L for b in Rr}
        m = {k: st.mean(v) for k, v in cells.items()}
        g = st.mean(m.values())
        row = {a: st.mean(m[(a, b)] for b in Rr) for a in L}
        col = {b: st.mean(m[(a, b)] for a in L) for b in Rr}
        R = {f"{a}->{b}": m[(a, b)] - row[a] - col[b] + g for a in L for b in Rr}
        nbar = st.mean(len(v) for v in cells.values())
        ss_int = nbar * sum(x * x for x in R.values())
        ss_w = sum(sum((x - st.mean(v)) ** 2 for x in v) for v in cells.values())
        df_w = sum(len(v) - 1 for v in cells.values())
        ms_int, ms_w = ss_int / 4, ss_w / df_w
        F = ms_int / ms_w if ms_w else float("inf")
        out[f"boundary_{p + 1}"] = {"residual": {k: round(v, 4) for k, v in R.items()}, "rms_residual": round(math.sqrt(st.mean(x * x for x in R.values())), 4),
                                    "F": round(F, 3), "df": [4, df_w], "p": round(f_sf(F, 4, df_w), 4),
                                    "sigma_int_est": round(math.sqrt(max(0.0, (ms_int - ms_w) / nbar)), 4),
                                    "sigma_within": round(math.sqrt(ms_w), 4),
                                    "row_effect_sd": round(st.pstdev(row.values()), 4), "col_effect_sd": round(st.pstdev(col.values()), 4)}
    return out


# ---------------------------------------------------------------- simulation

def simulate(sig_q, sig_int, sig_w, k=3, reps=4000, seed=7, n=3, K=3, sig_edge_main=0.03):
    """Expected true-J gain of DP (uses q and e) over per-segment picking (q only), both on noisy
    k-sample means.  True e = row + column + interaction; row/column effects SD sig_edge_main."""
    rng = random.Random(seed)
    gains, better, worse = [], 0, 0
    for _ in range(reps):
        q = [[rng.gauss(0, sig_q) for _ in range(K)] for _ in range(n)]
        e = []
        for p in range(n - 1):
            rw = [rng.gauss(0, sig_edge_main) for _ in range(K)]
            cl = [rng.gauss(0, sig_edge_main) for _ in range(K)]
            e.append([[rw[a] + cl[b] + rng.gauss(0, sig_int) for b in range(K)] for a in range(K)])
        noise = sig_w / math.sqrt(k)
        qm = [[x + rng.gauss(0, noise) for x in row] for row in q]
        em = [[[x + rng.gauss(0, noise) for x in r] for r in mat] for mat in e]

        def J(path, qq, ee):
            return sum(qq[i][c] for i, c in enumerate(path)) + sum(ee[i][path[i]][path[i + 1]] for i in range(n - 1))
        paths = list(itertools.product(range(K), repeat=n))
        ind = tuple(max(range(K), key=lambda c: qm[i][c]) for i in range(n))
        dp = max(paths, key=lambda p: J(p, qm, em))
        g = J(dp, q, e) - J(ind, q, e)
        gains.append(g)
        better += g > 1e-12
        worse += g < -1e-12
    return {"mean_gain_J": round(st.mean(gains), 4), "mean_gain_S": round(100 * st.mean(gains) / 5, 2),
            "p_dp_better": round(better / reps, 3), "p_dp_worse": round(worse / reps, 3)}


def main():
    res = {"methods": {}}
    for split in W.SPLITS:
        paths = methods(split)
        rows, rnd = evaluate(paths, split)
        res["methods"][split] = {"paths": {k: v for k, v in paths.items()}, "rows": rows, "random_mean": rnd}
    lf = local_flags()
    res["local_flags"] = lf[1] if lf else None
    res["interaction"] = {"J1": interaction(W.load("J2+J1")), "S2": interaction(W.load("J3+S2"))}
    sims = []
    for sig_w in (0.111, 0.173):
        for sig_int in (0.0, 0.02, 0.043, 0.08, 0.15, 0.3):
            for sig_q in (0.0, 0.049):
                sims.append({"sigma_w": sig_w, "sigma_int": sig_int, "sigma_q": sig_q, **simulate(sig_q, sig_int, sig_w)})
    res["simulation"] = {"note": "SIMULATED: N=3 positions, K=3, k=3 review samples, row/col seam effects SD 0.03", "rows": sims}
    dump("hybrid.json", res)
    # the chart is drawn by probes/r067_report_assets.py (records/R067/assets/dp_gain_sim.*)
    for split, blk in res["methods"].items():
        print(split, {r["method"]: (r["path"], r["J2 held-out"], r["J3 held-out"]) for r in blk["rows"]}, blk["random_mean"])
    print(json.dumps(res["interaction"], ensure_ascii=False)[:1500])
    for r in sims:
        print(r)


if __name__ == "__main__":
    main()
