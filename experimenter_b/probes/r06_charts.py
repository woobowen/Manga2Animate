"""R06 charts: cost vs quality (in-sample vs held-out), reviewer reliability vs k, review budget.  No calls."""
import json
import subprocess
from pathlib import Path

from m2a_b import svgplot

B = Path(__file__).resolve().parents[1]
A = B / "records/R06/assets"


def png(svg):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(svg), str(svg.with_suffix(".png"))], check=True)


def main():
    A.mkdir(parents=True, exist_ok=True)
    b3 = json.loads((B / "records/R06/b3.json").read_text(encoding="utf-8"))["policies"]
    b4 = json.loads((B / "records/R06/b4.json").read_text(encoding="utf-8"))["rows"]
    pts = []
    for name, lab in (("fixed_k1", "K=1"), ("fixed_k2", "K=2"), ("fixed_k3", "K=3")):
        s = b3[name]
        pts.append({"x": s["mean_spent"], "y": s["mean_S"], "label": lab, "series": "拆段·选片所用评审（样本内）"})
        pts.append({"x": s["mean_spent"], "y": s["mean_S_eval"], "label": lab, "series": "拆段·留出评审"})
    for name in ("satisfice", "ei_b2.0", "ei_b5.0", "upper_bound_r0.0821_b5.0"):
        s = b3[name]
        pts.append({"x": s["mean_spent"], "y": s["mean_S_eval"], "label": name.replace("upper_bound_r0.0821_", "ub_"),
                    "series": "自适应补生成·留出评审", "shape": "square"})
    for r in b4[:2]:
        pts.append({"x": r["cost"], "y": r["S_main"], "label": "整段" + ("K=1" if "K=1" in r["system"] else "K=2"), "series": "整段·选片所用评审（样本内）"})
        pts.append({"x": r["cost"], "y": r["S_eval"], "label": "整段" + ("K=1" if "K=1" in r["system"] else "K=2"), "series": "整段·留出评审"})
    svgplot.scatter(pts, A / "cost_quality.svg", "Love Hina：花得越多，样本内分越高，留出分不升", "平均视频费用（元）",
                    "S（0–100，模型评审）", width=900, lines=True)
    png(A / "cost_quality.svg")
    fz = json.loads((B / "records/R05/votes.json").read_text(encoding="utf-8"))["variance"]
    j3 = json.loads((B / "records/R05/j3s2/votes.json").read_text(encoding="utf-8"))["variance"]
    pts = []
    for src, data in (("冻结 J2/S1", fz), ("清单 J3/S2", j3)):
        for kind, nm in (("node", "单段 q"), ("edge", "接缝 e")):
            for k, v in data[kind]["reliability_k"].items():
                pts.append({"x": int(k), "y": v or 0.0, "series": f"{nm}·{src}"})
    svgplot.scatter(pts, A / "reliability.svg", "评审可靠度（单元间方差 / 总方差）随评审次数 k 的变化", "每单元评审次数 k",
                    "均值的可靠度", width=860, lines=True)
    png(A / "reliability.svg")
    b2 = json.loads((B / "records/R05/b2.json").read_text(encoding="utf-8"))
    pts = []
    for key, blk in b2.items():
        tag = "划分A" if key.startswith("select s1") else "划分B"
        for n, r in blk["strategies"].items():
            pts.append({"x": r["calls"], "y": r["gain_vs_random_S"], "label": n.split("（")[0].replace(" ε", "/ε"), "series": tag})
    svgplot.scatter(pts, A / "review_budget.svg", "评审调用次数与留出得分（相对随机挑选）", "每池评审调用次数", "留出 S − 随机挑选的留出 S", width=900)
    png(A / "review_budget.svg")
    print("ok")


if __name__ == "__main__":
    main()
