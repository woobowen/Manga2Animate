"""R07 report assets across the three stories (no API / video calls): summary tables and charts.

  python3 -m probes.r07_report_assets        -> records/R07/summary.json, records/R07/summary_tables.md, records/R07/assets/*.svg|png
"""

from __future__ import annotations

import json
import statistics as st
import subprocess
from pathlib import Path

from m2a_b import svgplot

B = Path(__file__).resolve().parents[1]
OUT = B / "records/R07"
A = OUT / "assets"
STORIES = ["lovehina", "kick", "elf3"]
NAMES = {"lovehina": "Love Hina（开发）", "kick": "kick（验证）", "elf3": "elf3（验证）"}
WAVES = {"lovehina": "W02", "kick": "W03", "elf3": "W04"}


def load(story, name):
    p = OUT / story / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def png(svg):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(svg), str(svg.with_suffix(".png"))], check=True)


def generation(story):
    rows = []
    for f in sorted((B / "records/runs" / WAVES[story]).glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        t = r.get("timing") or {}
        rows.append({"job": r["logical_job_id"], "status": r.get("execution_status"), "cost": r.get("actual_amount"),
                     "gen_s": (t.get("updated_at") - t.get("created_at")) if t.get("updated_at") and t.get("created_at") else None})
    ok = [r for r in rows if r["status"] == "SUCCEEDED"]
    return {"jobs": len(rows), "succeeded": len(ok), "cost": round(sum(r["cost"] or 0 for r in ok), 4),
            "gen_s_median": st.median([r["gen_s"] for r in ok if r["gen_s"]]) if any(r["gen_s"] for r in ok) else None}


def method_table(sel_all):
    order = ["first", "independent (J3)", "greedy (J3+J1)", "J2+J1 DP", "J3+J1 DP", "DINO only", "J3+DINO equal",
             "J3+DINO seam DP", "lazy DP (J3)", "UA-DP (J3)", "VRLV (main)", "VRLV-full (same objective)"]
    md = ["| 方法 | " + " | ".join(f"{NAMES[s]} 路径 / J3 留出 / J2 留出 / 调用" for s in sel_all) + " |",
          "|---|" + "---|" * len(sel_all)]
    for m in order:
        cells = []
        for s, sel in sel_all.items():
            r = next((x for x in sel["methods"]["A"]["rows"] if x["method"] == m), None)
            cells.append("—" if r is None else f"{r['path'] or '无合格'} / {r['S_heldout_J3']} / {r['S_heldout_J2']} / {r['calls']}")
        md.append(f"| {m} | " + " | ".join(cells) + " |")
    rnd = []
    for s, sel in sel_all.items():
        rq = sel["methods"]["A"]["random_qualified"]
        rnd.append(f"{rq['n_qualified']} 条合格 / {rq['S_heldout_J3']} / {rq['S_heldout_J2']} / —")
    md.append("| 随机（合格路径期望） | " + " | ".join(rnd) + " |")
    return "\n".join(md) + "\n"


def averages(sel_all):
    """Mean held-out S and calls per method over the stories, for each split (equal weight per story)."""
    out = {}
    for split in ("A", "B"):
        rows = {}
        for s, sel in sel_all.items():
            for r in sel["methods"][split]["rows"]:
                d = rows.setdefault(r["method"], {"J3": [], "J2": [], "calls": [], "qualified": []})
                d["J3"].append(r["S_heldout_J3"])
                d["J2"].append(r["S_heldout_J2"])
                d["calls"].append(r["calls"])
                d["qualified"].append(r["qualified_J3"])
            d = rows.setdefault("random (qualified)", {"J3": [], "J2": [], "calls": [], "qualified": []})
            rq = sel["methods"][split]["random_qualified"]
            d["J3"].append(rq["S_heldout_J3"]); d["J2"].append(rq["S_heldout_J2"]); d["calls"].append(None); d["qualified"].append(True)
        out[split] = {m: {"J3_mean": round(st.mean(x for x in d["J3"] if x is not None), 2) if any(x is not None for x in d["J3"]) else None,
                          "J2_mean": round(st.mean(x for x in d["J2"] if x is not None), 2) if any(x is not None for x in d["J2"]) else None,
                          "calls_mean": round(st.mean(x for x in d["calls"] if x is not None), 1) if any(x is not None for x in d["calls"]) else None,
                          "qualified": f"{sum(bool(q) for q in d['qualified'])}/{len(d['qualified'])}"} for m, d in rows.items()}
    return out


def charts(sel_all):
    A.mkdir(parents=True, exist_ok=True)
    for s, sel in sel_all.items():
        pol = sel["b3"]["policies"]
        pts = []
        for K in (1, 2, 3):
            pts.append({"x": pol[f"fixed_k{K}"]["mean_spent"], "y": pol[f"fixed_k{K}"]["S_heldout_J3"], "series": "每段 K 条 + 原 J3 DP", "label": f"K={K}"})
            r = pol[f"VRLV at K={K}"]
            if r["S_heldout_J3"] is not None:
                pts.append({"x": r["mean_spent"], "y": r["S_heldout_J3"], "series": "每段 K 条 + VRLV（主方法）", "label": f"K={K}", "shape": "square"})
        for name, lab in (("satisfice", "合格即停"), ("ei_b2.0", "EI b=2"), (next((k for k in pol if k.startswith("ei_b2xR")), None), "EI×可靠度")):
            if name in pol:
                pts.append({"x": pol[name]["mean_spent"], "y": pol[name]["S_heldout_J3"], "series": "补生成策略（回放）", "label": lab})
        for r in (sel.get("b4") or {}).get("rows", [])[:2]:
            if r["S_heldout_J3"] is not None:
                k = "1" if "K=1" in r["system"] else "2"
                pts.append({"x": r["cost"], "y": r["S_heldout_J3"], "series": "整段生成", "label": f"整段 K={k}", "shape": "square"})
        rq = sel["methods"]["A"]["random_qualified"]["S_heldout_J3"]
        if rq is not None:
            pts.append({"x": 22.5423, "y": rq, "series": "K=3 池中随机挑合格路径", "label": "随机"})
        svgplot.scatter(pts, A / f"cost_quality_{s}.svg", f"{NAMES[s]}：视频费用与 J3 留出分（模型参照）", "视频费用（元）", "J3 留出 S",
                        width=820, height=460, lines=True)
        png(A / f"cost_quality_{s}.svg")
    pts = []
    for s, sel in sel_all.items():
        for r in sel["methods"]["A"]["rows"]:
            if r["method"] in ("J3+J1 DP", "lazy DP (J3)", "UA-DP (J3)", "VRLV (main)") and r["S_heldout_J3"] is not None:
                pts.append({"x": r["calls"], "y": r["S_heldout_J3"], "series": NAMES[s], "label": r["method"].split(" (")[0]})
    svgplot.scatter(pts, A / "review_cost.svg", "评审调用次数与 J3 留出分（划分 A，模型参照）", "评审调用次数", "J3 留出 S", width=860, height=480)
    png(A / "review_cost.svg")


def main():
    sel_all = {s: load(s, "select.json") for s in STORIES if load(s, "select.json")}
    summary = {"generation": {s: generation(s) for s in STORIES if s != "lovehina"},
               "lazy_live": {s: {k: v for k, v in (load(s, "lazy_live.json") or {}).items() if k in ("status", "path", "calls", "tokens", "wall_s", "order")}
                             for s in STORIES if load(s, "lazy_live.json")}}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    md = ["## 三个故事的选片方法对比（划分 A：选片 s1–s3，留出 s4–s5；路径码为每段所选候选的编号）\n", method_table(sel_all)]
    av = averages(sel_all)
    summary["averages"] = av
    md += ["\n## 三个故事等权平均（模型参照；两种划分）\n", "| 方法 | A：J3 留出 | A：J2 留出 | B：J3 留出 | B：J2 留出 | 平均调用（A） | J3 合格（A） |",
           "|---|---|---|---|---|---|---|"]
    for m in av["A"]:
        a, b = av["A"][m], av["B"].get(m, {})
        md.append(f"| {m} | {a['J3_mean']} | {a['J2_mean']} | {b.get('J3_mean')} | {b.get('J2_mean')} | {a['calls_mean']} | {a['qualified']} |")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (OUT / "summary_tables.md").write_text("\n".join(md), encoding="utf-8")
    charts(sel_all)
    print("\n".join(md))
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:2000])


if __name__ == "__main__":
    main()
