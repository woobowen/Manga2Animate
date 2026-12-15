"""R06 supplement: tables and charts for the report, rebuilt from the records (no API, no video calls).

Run from experimenter_b/:  python3 -m probes.r067_report_assets
Writes records/R067/tables.md and records/R067/assets/*.svg|png.
"""

from __future__ import annotations

import json
import statistics as st
import subprocess
from pathlib import Path

from m2a_b import svgplot

B = Path(__file__).resolve().parents[1]
OUT = B / "records/R067"
A = OUT / "assets"


def load(p):
    p = B / p
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def png(svg):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(svg), str(svg.with_suffix(".png"))], check=True)


def fixes_table():
    md = ["### 表 S1 代码修正前后（B1 固定池选片，事实与待核规则统一后）\n",
          "| 评审组合 | 划分 | 修正前 DP 路径（d2db4c4） | 修正后 DP 路径 | 修正后完全并列/1SE 近似并列 | 待核与复评 | 修正后留出 S |", "|---|---|---|---|---|---|---|"]
    old = {("J2+J1", "A"): load("records/R05/b1.json"), ("J3+S2", "A"): load("records/R05/j3s2/b1.json")}
    for rv in ("J2+J1", "J3+S2", "J3+J1", "J2+S2"):
        b1 = load(f"records/R061/{rv.replace('+', '_')}/b1.json")
        for sp, r in b1.items():
            o = old.get((rv, sp))
            op = "—"
            if o:
                m = next(x for x in o["methods"] if x["method"] == "dp")
                op = "".join(c[-1] for c in m["path"]) + ("（含待核 " + ",".join(m["pending_or_fail"]) + "）" if m["pending_or_fail"] else "")
            dp = next(x for x in r["methods"] if x["method"] == "dp")
            md.append(f"| {rv} | {sp} | {op} | {dp['code']} | {r['exact_ties_top']} / {r['near_ties_1se']} | "
                      f"{'复评解除：' + ','.join(r['escalated']) if r['escalated'] else '无'} | {dp['S_heldout']:.2f} |")
    return "\n".join(md) + "\n"


def reliability_table():
    md = ["### 表 S2 评审可靠度：合并口径与分位置口径（每单元 5 次样本）\n",
          "| 评审 | 单元 | 单元内 SD | 合并 3 次可靠度 | 分位置 3 次可靠度 | 分位置 5 次可靠度 |", "|---|---|---|---|---|---|"]
    seen = set()
    for rv in ("J2+J1", "J3+S2"):
        v = load(f"records/R061/{rv.replace('+', '_')}/votes.json")["variance"]
        seg, seam = rv.split("+")
        for kind, name in (("node", seg), ("edge", seam)):
            if name in seen:
                continue
            seen.add(name)
            x = v[kind]
            md.append(f"| {name} | {'单段 q' if kind == 'node' else '接缝 e'} | {x['within_sd']} | {x['pooled']['reliability_k']['3']} | "
                      f"{x['within_slot']['reliability_k']['3']} | {x['within_slot']['reliability_k']['5']} |")
    an = load("records/R063/analysis.json")
    if an:
        md += ["\n同样每单元 3 次样本（J2 s1–s3、J3 t1–t3、J4 u1–u3）时的单段可靠度：\n",
               "| 提示词 | 单元内 SD | 分位置 3 次可靠度 |", "|---|---|---|"]
        for k in ("J2", "J3", "J4"):
            x = an["reliability_equal_n"].get(k)
            if x:
                md.append(f"| {k} | {x['within_sd']} | {x['within_slot']['reliability_k']['3']} |")
    return "\n".join(md) + "\n"


def vision_tables():
    v = load("records/R062/vision.json")
    md = ["### 表 S3 DINOv2 分镜匹配的消融（每段排序，左为最好；路径 = 逐段第一）\n",
          "| 配置 | 整图 CLS 有序 | 局部 patch 有序 | 局部 patch 无序 | 局部 patch 倒序（对照） | 局部有序的段内领先幅度 |", "|---|---|---|---|---|---|"]
    names = {"C0_audit_replica": "C0 复核原型复现（JPEG 预览、224×224、int8）", "C1_lossless_refs": "C1 改用无损分镜",
             "C2_default": "C2 默认：无损分镜、保持宽高比、int8", "C3_fp32": "C3 fp32 模型", "C4_grey": "C4 灰度输入",
             "C5_phase_0.125s": "C5 抽帧相位平移 0.125 s"}
    for n, c in v["configs"].items():
        rk = c["rankings"]
        md.append(f"| {names[n]} | {rk['cls_score']['path']}（{'/'.join(rk['cls_score']['order'])}） | {rk['patch_score']['path']}（{'/'.join(rk['patch_score']['order'])}） | "
                  f"{rk['patch_unordered']['path']} | {rk['patch_reverse']['path']} | {', '.join(f'{m:.4f}' for m in rk['patch_score']['margins'])} |")
    base = v["configs"]["C2_default"]["clips"]
    ph = v["configs"]["C5_phase_0.125s"]["clips"]
    jit = st.pstdev([ph[c]["patch"]["score"] - base[c]["patch"]["score"] for c in base]) / 2 ** 0.5
    rel = []
    for p in "123":
        xs = [base[f"s{p}c{k}"]["patch"]["score"] for k in "123"]
        rel.append(st.variance(xs))
    b = max(0.0, st.mean(rel) - jit ** 2)
    md.append(f"\n抽帧相位造成的单条分数波动 SD ≈ {jit:.4f}；同段候选间方差扣除该波动后的可靠度 ≈ {b / (b + jit ** 2):.3f}"
              f"（逐段：{', '.join(f'段{p} 候选 SD {st.stdev([base[f's{p}c{k}']['patch']['score'] for k in '123']):.4f}' for p in '123')}）。\n")
    md += ["\n### 表 S4 多分镜泛化：真实分镜顺序在全部 720 种排列中的名次（越小越好）\n",
           "| 视频 | 分镜数 | 局部 patch 名次 | 整图 CLS 名次 | patch 正序/倒序分 | 对齐切点落在实测镜头切换 ±0.5 s 内 |", "|---|---|---|---|---|---|"]
    for k, m in v["multi_panel"].items():
        if m.get("status"):
            md.append(f"| {k} | — | 分镜自动检测失败（未调参，排除） | — | — | — |")
            continue
        md.append(f"| {k} | {m['n_panels']} | {m['patch']['rank_of_true_order']}/720 | {m['cls']['rank_of_true_order']}/720 | "
                  f"{m['patch']['score']:.3f}/{m['patch']['reverse']:.3f} | {m['patch']['cuts_within_0.5s_of_shot_cut']}/5 |")
    ch = v["characters"]
    md += ["\n### 表 S5 人物与局部区域（动漫人物检测 + CCIP 身份 + 人物区域 DINOv2）\n",
           "| 候选 | 有序局部匹配 V | 人物区域相似度 | 与分镜人物同一身份比例 | 镜头内身份跳变 | 最长静止 秒 | 动态程度 |", "|---|---|---|---|---|---|---|"]
    for c in base:
        x = ch["clips"][c]
        mo = v["motion"][c]
        md.append(f"| {c} | {base[c]['patch']['score']:.4f} | {x['person_region_sim']} | {x['match_storyboard_rate']} | "
                  f"{len(x['identity_jumps_within_shot'])} | {mo['longest_static_s']} | {mo['dynamic_degree']:.2f} |")
    sm = {}
    for k, s in ch["seams"].items():
        sm.setdefault(k[:2] + "→" + k.split("->")[1][:2], {}).setdefault(s["status"], 0)
        sm[k[:2] + "→" + k.split("->")[1][:2]][s["status"]] += 1
    md.append(f"\n接缝两侧的人物身份（CCIP）：{sm}。第 1→2 段是合法换主体（女生 → 男生和柱子），因此“找不到同一人物”不是错误；第 2→3 段 9 对都找到同一人物，没有区分度。\n")
    return "\n".join(md) + "\n"


def controls_table():
    vd = load("records/R064/vision_detect.json")
    md = ["### 表 S6 构造对照：零调用视觉规则的命中与误报（每类 9 条，规则预先固定）\n",
          "| 类别 | 应报警 | 顺序规则 | 段内排名末位 | 重复静帧规则 | 光流残差规则 | 任一规则 | 时间命中 | 配对 AUC：V 下降 / 顺序差下降 / 弱匹配峰 |",
          "|---|---|---|---|---|---|---|---|---|"]
    exp = {"orig": "否", "benign_crf32": "否", "benign_zoom": "否", "benign_tone": "否", "reverse": "是", "missing_action": "是",
           "local_glitch": "是", "freeze": "是"}
    for k, s in vd["summary"].items():
        th = "—"
        if k == "local_glitch":
            th = f"光流 {s['glitch_time_hit']}；局部弱匹配 {s['local_time_hit']}（区域 IoU {s['local_region_iou_mean']}）"
        if k == "freeze":
            th = f"静帧 {s['static_time_hit']}"
        md.append(f"| {k} | {exp[k]} | {s['flag_order']} | {s['flag_rank']} | {s['flag_static']} | {s['flag_glitch']} | {s['any_flag']} | {th} | "
                  f"{s['auc_V_drop']} / {s['auc_order_gap_drop']} / {s['auc_weak_peak']} |")
    an = load("records/R063/analysis.json")
    if an and an.get("controls"):
        md += ["\n### 表 S7 构造对照：大模型评审（每条 1 次样本）\n",
               "| 类别 | 应报警 | J3 报警率 | J3 配对降分 | J3 时间命中 | J4 报警率 | J4 配对降分 | J4 时间命中 | J3/J4 事实 FAIL 率 |", "|---|---|---|---|---|---|---|---|---|"]
        c3, c4 = an["controls"]["J3"], an["controls"]["J4"]
        for k in exp:
            a, b = c3.get(k, {}), c4.get(k, {})
            md.append(f"| {k} | {exp[k]} | {a.get('flag_rate')} | {a.get('paired_drop_rate')} | {a.get('time_hit_rate')} | {b.get('flag_rate')} | "
                      f"{b.get('paired_drop_rate')} | {b.get('time_hit_rate')} | {a.get('fact_fail_rate')}/{b.get('fact_fail_rate')} |")
        if an["controls"].get("L1"):
            md += ["\n局部复核 L1（窗口由 DINOv2 弱匹配峰给出，每窗口 1 次样本）：\n", "| 类别 | 窗口数 | 判 DEFECT 比例 | 窗口落在编辑处 | 命中（DEFECT 且窗口对） |", "|---|---|---|---|---|"]
            for k, s in an["controls"]["L1"].items():
                md.append(f"| {k} | {s['n']} | {s['defect_rate']} | {s['window_on_edit_rate']} | {s['hit_rate']} |")
        sr, cs = (an.get("spec_rule") or {}).get("controls"), an.get("controls_spec")
        if sr and cs:
            def split(d, key):
                a = [v[key] > 0 for k, v in d.items() if k.startswith("s1c2__")]
                b = [v[key] > 0 for k, v in d.items() if not k.startswith("s1c2__")]
                return f"{sum(a)}/{len(a)}", f"{sum(b)}/{len(b)}"
            d1, d2 = split(sr, "conflict"), split(cs, "contradict")
            md += ["\n规格核对（输入为构造对照的 J4 盲观察；s1c2 派生的 8 条都带着那把金属刀，其余 64 条没有）：\n",
                   "| 方法 | s1c2 派生对照被标出 | 其余对照被标出（误报） |", "|---|---|---|",
                   f"| 确定性规格核对（事后设计） | {d1[0]} | {d1[1]} |", f"| 大模型规格核对（文字） | {d2[0]} | {d2[1]} |"]
    return "\n".join(md).replace("| None", "| —").replace("0/0 |", "0 / 0 |") + "\n"


def hybrid_table():
    h = load("records/R065/hybrid.json")
    md = ["### 表 S8 选片方法对比（同一 3×3 池；评价列为不参与选片的留出模型评审，不是人工真值）\n",
          "| 方法 | 划分 A 路径 | A：J2 留出 | A：J3 留出 | 划分 B 路径 | B：J2 留出 | B：J3 留出 | 是否含 s1c2 |", "|---|---|---|---|---|---|---|---|"]
    A_, B_ = h["methods"]["A"], h["methods"]["B"]
    rb = {r["method"]: r for r in B_["rows"]}
    for r in A_["rows"]:
        b = rb.get(r["method"], {})
        md.append(f"| {r['method']} | {r['path']} | {r['J2 held-out']} | {r['J3 held-out']} | {b.get('path')} | {b.get('J2 held-out')} | "
                  f"{b.get('J3 held-out')} | {'是' if r['contains_s1c2'] or b.get('contains_s1c2') else '否'} |")
    md.append(f"| 27 条随机均值 | — | {A_['random_mean']['J2 held-out']} | {A_['random_mean']['J3 held-out']} | — | "
              f"{B_['random_mean']['J2 held-out']} | {B_['random_mean']['J3 held-out']} | — |")
    md += ["\n### 表 S9 接缝组合效应（双因素方差分析，每格 5 次样本）\n",
           "| 接缝提示词 | 边界 | 交互 F | p | 交互 SD 估计 | 单次噪声 SD | 行效应 SD | 列效应 SD |", "|---|---|---|---|---|---|---|---|"]
    for name, blk in h["interaction"].items():
        for bd, x in blk.items():
            md.append(f"| {name} | {bd[-1]} | {x['F']} | {x['p']} | {x['sigma_int_est']} | {x['sigma_within']} | {x['row_effect_sd']} | {x['col_effect_sd']} |")
    return "\n".join(md) + "\n"


def charts():
    A.mkdir(parents=True, exist_ok=True)
    h = load("records/R065/hybrid.json")
    pts = [{"x": r["sigma_int"], "y": r["mean_gain_S"], "label": "", "series": f"噪声{r['sigma_w']} 段内差{r['sigma_q']}"}
           for r in h["simulation"]["rows"]]
    svgplot.scatter(pts, A / "dp_gain_sim.svg", "模拟：整体 DP 比逐段挑选多得的真值分（3 段×3 条，每单元 3 次评审）",
                    "接缝组合效应的真实标准差", "期望增益（S 分）", lines=True)
    png(A / "dp_gain_sim.svg")
    an = load("records/R063/analysis.json")
    v = load("records/R061/J2_J1/votes.json")["variance"]
    v3 = load("records/R061/J3_S2/votes.json")["variance"]
    pts = [{"x": 1, "y": v["node"]["within_slot"]["reliability_k"]["3"], "label": "J2", "series": "单段（分位置，5 次样本估计）"},
           {"x": 2, "y": v3["node"]["within_slot"]["reliability_k"]["3"], "label": "J3", "series": "单段（分位置，5 次样本估计）"},
           {"x": 3, "y": v["edge"]["within_slot"]["reliability_k"]["3"], "label": "J1-seam", "series": "接缝（分位置）"},
           {"x": 4, "y": v3["edge"]["within_slot"]["reliability_k"]["3"], "label": "S2", "series": "接缝（分位置）"}]
    if an and an["reliability_equal_n"].get("J4"):
        for i, k in enumerate(("J2", "J3", "J4")):
            pts.append({"x": 5 + i, "y": an["reliability_equal_n"][k]["within_slot"]["reliability_k"]["3"], "label": k + "(3样本)",
                        "series": "单段（分位置，3 次样本估计）", "shape": "square"})
    svgplot.scatter(pts, A / "reliability_s.svg", "评审的 3 次平均可靠度（分位置口径）", "评审设置", "可靠度")
    png(A / "reliability_s.svg")


def fill_report(md, report=B / "records/R06补充报告.zh-CN.md"):
    """Put each '### 表 Sx' block into the report between <!-- Sx --> and <!-- /Sx --> markers
    (a first run replaces the {{TABLE_Sx}} placeholder).  Idempotent: rerun after new records."""
    import re
    blocks = {}
    for part in re.split(r"(?m)^(?=### 表 S\d)", md):
        m = re.match(r"### 表 (S\d)", part)
        if m:
            blocks[m.group(1)] = part.strip() + "\n"
    text = report.read_text(encoding="utf-8")
    for k, b in blocks.items():
        wrapped = f"<!-- {k} -->\n{b}<!-- /{k} -->"
        if "{{TABLE_" + k + "}}" in text:
            text = text.replace("{{TABLE_" + k + "}}", wrapped)
        else:
            text = re.sub(rf"<!-- {k} -->.*?<!-- /{k} -->", lambda _: wrapped, text, flags=re.S)
    report.write_text(text, encoding="utf-8")
    return sorted(blocks)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = [fixes_table(), reliability_table(), vision_tables(), controls_table(), hybrid_table()]
    (OUT / "tables.md").write_text("\n".join(md), encoding="utf-8")
    charts()
    print("filled", fill_report("\n".join(md)))


if __name__ == "__main__":
    main()
