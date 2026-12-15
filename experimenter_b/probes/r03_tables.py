"""R03: turn the R02 outputs into report tables (markdown) and evidence sheets.

Run from experimenter_b/:  python3 -m probes.r03_tables
Reads records/R02/*.json and the review cache; writes records/R03/tables.md,
records/R03/stats.json and sheets under records/R03/assets/.  No network.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from m2a_b import media

B = Path(__file__).resolve().parents[1]
R02 = B / "records/R02"
OUT = B / "records/R03"
ASSETS = OUT / "assets"
CACHE = B / "records/judge_cache"


def load(name):
    return json.loads((R02 / name).read_text(encoding="utf-8"))


def raw(key):
    return json.loads((CACHE / f"{key}.json").read_text(encoding="utf-8"))


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return round(num / den, 3) if den else None


def tok(u):
    return (u or {}).get("total_tokens", 0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    segs, ctrl, seams, pairs = load("segments.json"), load("controls.json"), load("seams.json"), load("pairs.json")
    emb, obj = load("embed.json"), load("objective.json")
    md, stats = [], {}

    # ---- P1 vs P2
    md.append("### 表 R02-1 单段审核：每秒 1 帧（P1）与 2 fps+加密（P2）\n")
    md.append("| 视频 | 段 | 抽帧 P1/P2 | token P1/P2 | 耗时秒 P1/P2 | q P1/P2 | 事实结论 P1 → P2 | 未知 P1/P2 | 证据可定位 P1/P2 |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    by = {(r["video"], r["segment"], r["plan"]): r for r in segs}
    changed = same = 0
    unk = {"P1": 0, "P2": 0}
    toks = {"P1": [], "P2": []}
    lat = {"P1": [], "P2": []}
    for vid in ("c1", "c2", "paper"):
        for s in (1, 2, 3):
            a, b = by[(vid, s, "P1")], by[(vid, s, "P2")]
            sa, sb = a["summary"], b["summary"]
            facts = []
            for fid in sa["facts"]:
                x, y = sa["facts"][fid]["status"], sb["facts"][fid]["status"]
                facts.append(f"{fid.split('-')[-1]} {x}" + ("" if x == y else f"→**{y}**"))
                changed += x != y
                same += x == y
            unk["P1"] += sa["fact_unknown"]
            unk["P2"] += sb["fact_unknown"]
            for pn, r in (("P1", a), ("P2", b)):
                toks[pn].append(tok(r["usage"]))
                lat[pn].append(r["elapsed_s"])
            md.append(f"| {vid} | {s} | {a['n_frames']}/{b['n_frames']} | {tok(a['usage'])}/{tok(b['usage'])} | "
                      f"{a['elapsed_s']}/{b['elapsed_s']} | {sa['q']}/{sb['q']} | {'；'.join(facts)} | "
                      f"{sa['fact_unknown']}/{sb['fact_unknown']} | {sa['located_ratio']}/{sb['located_ratio']} |")
    stats["p1_p2"] = {"fact_verdicts_same": same, "fact_verdicts_changed": changed, "unknown": unk,
                      "mean_tokens": {k: round(sum(v) / len(v)) for k, v in toks.items()},
                      "mean_latency_s": {k: round(sum(v) / len(v), 1) for k, v in lat.items()},
                      "q_pairs": [[by[(v, s, "P1")]["summary"]["q"], by[(v, s, "P2")]["summary"]["q"]]
                                  for v in ("c1", "c2", "paper") for s in (1, 2, 3)]}
    md.append(f"\n事实结论 P1 与 P2 相同 {same} 项、不同 {changed} 项；未知 P1 {unk['P1']}、P2 {unk['P2']}。"
              f"平均 token P1 {stats['p1_p2']['mean_tokens']['P1']}、P2 {stats['p1_p2']['mean_tokens']['P2']}；"
              f"平均耗时 P1 {stats['p1_p2']['mean_latency_s']['P1']} 秒、P2 {stats['p1_p2']['mean_latency_s']['P2']} 秒。\n")

    # ---- observations on flagged moments
    md.append("### 表 R02-2 观察项与画面完整性（模型原话摘录）\n")
    md.append("| 视频 | 段 | 抽帧 | 观察项记录 | 画面完整性 |")
    md.append("|---|---|---|---|---|")
    for vid in ("c1", "c2", "paper"):
        for s in (1, 2, 3):
            for pn in ("P1", "P2"):
                rec = raw(by[(vid, s, pn)]["key"]).get("parsed", {})
                ob = "；".join(f"{o.get('seen', '')}（{o.get('evidence', '')}）" for o in rec.get("observations", []) or [])
                integ = [i for i in rec.get("items", []) or [] if "完整" in str(i.get("name"))]
                it = f"{integ[0].get('score')}：{integ[0].get('reason', '')}" if integ else "—"
                md.append(f"| {vid} | {s} | {pn} | {ob[:160]} | {it[:120]} |")

    # ---- controls
    md.append("\n### 表 R02-3 负对照与重复调用（c1，P2）\n")
    md.append("| 对照 | 段 | 帧数 | q | 事实结论 | 与原 P2 相比 |")
    md.append("|---|---|---|---|---|---|")
    stats["controls"] = []
    for r in ctrl:
        s = r["summary"]
        base = by[("c1", r["segment"], "P2")]["summary"]
        facts = "；".join(f"{k.split('-')[-1]} {v['status']}" for k, v in s["facts"].items())
        diff = sum(s["facts"][k]["status"] != base["facts"][k]["status"] for k in s["facts"])
        md.append(f"| {r['control']}{'（帧来自第 %d 段）' % r['frames_from'] if r['control'] == 'mismatch' else ''} | "
                  f"{r['segment']} | {r['n_frames']} | {s['q']} | {facts} | 事实变化 {diff} 项，q {base['q']}→{s['q']} |")
        stats["controls"].append({"control": r["control"], "segment": r["segment"], "q": s["q"], "q_base": base["q"],
                                  "fact_changes": diff, "facts": {k: v["status"] for k, v in s["facts"].items()}})

    # ---- seams
    md.append("\n### 表 R02-4 接缝审核 e（行：前段来源，列：后段来源；对角线是同一条整片内部的真实切镜）\n")
    stats["seams"] = {}
    for sf in (1, 2):
        md.append(f"\n第 {sf}→{sf + 1} 段接缝\n")
        md.append("| 前段 \\ 后段 | c1 | c2 | paper |")
        md.append("|---|---|---|---|")
        for a in ("c1", "c2", "paper"):
            row = []
            for b in ("c1", "c2", "paper"):
                r = [x for x in seams if x["from_seg"] == sf and x["a"] == a and x["b"] == b][0]
                row.append(str(r["summary"]["e"]))
                stats["seams"][f"{sf}{sf + 1}:{a}->{b}"] = r["summary"]["e"]
            md.append(f"| {a} | " + " | ".join(row) + " |")
    diag = [v for k, v in stats["seams"].items() if k.split(":")[1].split("->")[0] == k.split("->")[1]]
    off = [v for k, v in stats["seams"].items() if k.split(":")[1].split("->")[0] != k.split("->")[1]]
    md.append(f"\n同一整片内部切镜平均 e={round(sum(diag) / len(diag), 3)}（{len(diag)} 对），"
              f"跨候选拼接平均 e={round(sum(off) / len(off), 3)}（{len(off)} 对）。\n")

    # ---- pairs
    md.append("### 表 R02-5 整片比较与换序复评\n")
    md.append("| X | Y | 整体 | 剧情忠实 | 整片连贯 | 动作与观感 | 换算成“偏好哪条” |")
    md.append("|---|---|---|---|---|---|---|")
    stats["pairs"] = []
    for r in pairs:
        s = r["summary"] or {}
        pick = {"X": r["X"], "Y": r["Y"]}.get(s.get("overall"), s.get("overall"))
        md.append(f"| {r['X']} | {r['Y']} | {s.get('overall')} | {s['dims']['剧情忠实']} | {s['dims']['整片连贯']} | "
                  f"{s['dims']['动作与观感']} | {pick} |")
        stats["pairs"].append({"X": r["X"], "Y": r["Y"], "overall": s.get("overall"), "preferred": pick})

    # ---- embedding proxies vs judge
    md.append("\n### 表 R02-6 免费客观代理（ecnu-embedding-vl）与审核分的一致性\n")
    md.append("| 视频 | 段 | 分镜对齐 | 剧本文本对齐 | 帧间一致 | 审核 q（P2） | 近静止比例 | 平均运动 |")
    md.append("|---|---|---|---|---|---|---|---|")
    ob = {r["video"]: {s["segment"]: s for s in r["segments"]} for r in obj}
    qs, pa, ta = [], [], []
    for u in emb["units"]:
        q = by[(u["video"], u["segment"], "P2")]["summary"]["q"]
        o = ob[u["video"]][u["segment"]]
        md.append(f"| {u['video']} | {u['segment']} | {u['panel_alignment']} | {u['text_alignment']} | "
                  f"{u['frame_consistency']} | {q} | {o['static_ratio']} | {o['mean_motion']} |")
        qs.append(q)
        pa.append(u["panel_alignment"])
        ta.append(u["text_alignment"])
    es, ss = [], []
    for sm in emb["seams"]:
        es.append(stats["seams"][f"{sm['from_seg']}{sm['from_seg'] + 1}:{sm['a']}->{sm['b']}"])
        ss.append(sm["seam_similarity"])
    stats["proxy_corr"] = {"q_vs_panel_alignment": spearman(qs, pa), "q_vs_text_alignment": spearman(qs, ta),
                           "e_vs_seam_similarity": spearman(es, ss), "n_units": len(qs), "n_seams": len(es)}
    md.append(f"\nSpearman 相关（样本很少，只作方向参考）：q 与分镜对齐 {stats['proxy_corr']['q_vs_panel_alignment']}，"
              f"q 与文本对齐 {stats['proxy_corr']['q_vs_text_alignment']}（{len(qs)} 个单元）；"
              f"e 与接缝相似度 {stats['proxy_corr']['e_vs_seam_similarity']}（{len(es)} 对）。\n")

    # ---- usage totals
    calls = [json.loads(x) for x in (B / "records/review_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    r02 = [c for c in calls if str(c.get("tag", "")).startswith("R02/")]
    ecalls = [json.loads(x) for x in (B / "records/embed_calls.jsonl").read_text(encoding="utf-8").splitlines()] \
        if (B / "records/embed_calls.jsonl").exists() else []
    stats["usage"] = {"judge_calls": len(r02), "judge_tokens": sum(tok(c["usage"]) for c in r02),
                      "judge_images": sum(c["n_images"] for c in r02),
                      "judge_seconds_sum": round(sum(c["elapsed_s"] for c in r02), 1),
                      "returned_models": sorted({c["returned_model"] for c in r02}),
                      "parse_failures": sum(not c["parse_ok"] for c in r02),
                      "embed_requests": len(ecalls), "embed_tokens": sum(tok(c["usage"]) for c in ecalls)}
    md.append(f"### 调用量\n\nR02 审核调用 {stats['usage']['judge_calls']} 次，共 {stats['usage']['judge_tokens']} token、"
              f"{stats['usage']['judge_images']} 张图，单次耗时合计 {stats['usage']['judge_seconds_sum']} 秒（3 路并发）；"
              f"返回模型 {stats['usage']['returned_models']}；JSON 解析失败 {stats['usage']['parse_failures']} 次。"
              f"向量调用 {stats['usage']['embed_requests']} 次，共 {stats['usage']['embed_tokens']} token。视频生成费用 0 元。\n")

    # ---- stability (R02b) and frozen-setup check (R02d)
    import statistics as st
    stab = load("stability.json")
    md.append("\n### 表 R02-7 重复调用的稳定性（同一输入、同一提示词）\n")
    md.append("| 视频 | 段 | J1 各次 q | J2 各次 q | 不一致的事实（J1 / J2 各次结论） |")
    md.append("|---|---|---|---|---|")
    for u in stab["units"]:
        bad = [f"{k.split('-')[-1]} J1{v['J1']} J2{v['J2']}" for k, v in u["facts"].items()
               if len(set(v["J1"])) > 1 or len(set(v["J2"])) > 1]
        md.append(f"| {u['video']} | {u['segment']} | {u['q_j1']} | {u['q_j2']} | {'；'.join(bad) or '—'} |")
    within = [st.pstdev(v) for v in stab["seams"].values()]
    means = [st.mean(v) for v in stab["seams"].values()]
    stats["seam_noise"] = {"pairs": stab["seams"], "mean_within_sd": round(st.mean(within), 3),
                           "sd_of_pair_means": round(st.pstdev(means), 3)}
    md.append(f"\n接缝分 e 重复 3 次：同一对内的平均标准差 {stats['seam_noise']['mean_within_sd']}，"
              f"6 对之间均值的标准差 {stats['seam_noise']['sd_of_pair_means']}。\n")
    for ver in ("v2.1", "v2.2"):
        f = R02 / f"fact_fix_S2F3_{ver}.json"
        if f.exists():
            rows = json.loads(f.read_text(encoding="utf-8"))
            ok = sum(r["facts"]["lovehina-S2-F3"] == "PASS" for r in rows)
            stats[f"S2F3_{ver}_pass"] = [ok, len(rows)]
    fz = load("frozen_check.json")
    from collections import Counter
    c = Counter(v for r in fz["rows"] for v in r["facts"].values())
    q_within = [st.pstdev(u["q_samples"]) for u in fz["units"]]
    stats["frozen_check"] = {"single_verdicts": dict(c), "n_single": sum(c.values()),
                             "majority": dict(Counter(v for u in fz["units"] for v in u["majority"].values())),
                             "unanimous": [sum(u["facts_unanimous"] for u in fz["units"]), sum(u["n_facts"] for u in fz["units"])],
                             "q_within_sd": round(st.mean(q_within), 3),
                             "q_sd_of_unit_means": round(st.pstdev([u["q_mean"] for u in fz["units"]]), 3),
                             "tokens": sum(r["usage"]["total_tokens"] for r in fz["rows"]),
                             "mean_latency_s": round(st.mean(r["elapsed_s"] for r in fz["rows"]), 1)}
    md.append("### 表 R02-8 拟冻结设置的复核（事实 v3、J2、P2、每单元 3 次）\n")
    md.append("| 视频 | 段 | 3 次 q | q 均值 | 多数结论 |")
    md.append("|---|---|---|---|---|")
    for u in fz["units"]:
        md.append(f"| {u['video']} | {u['segment']} | {u['q_samples']} | {u['q_mean']} | "
                  + "；".join(f"{k.split('-')[-1]} {v}" for k, v in u["majority"].items()) + " |")
    md.append(f"\n单次结论 {dict(c)}（共 {sum(c.values())} 个）；多数结论 {stats['frozen_check']['majority']}。"
              f"q 的单元内标准差 {stats['frozen_check']['q_within_sd']}，单元间均值标准差 {stats['frozen_check']['q_sd_of_unit_means']}。\n")
    allcalls = [json.loads(x) for x in (B / "records/review_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    stats["usage_all_phase1"] = {"judge_calls": len(allcalls), "judge_tokens": sum(tok(c["usage"]) for c in allcalls),
                                 "judge_images": sum(c["n_images"] for c in allcalls)}
    (OUT / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
