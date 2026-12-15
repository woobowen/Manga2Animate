"""R06.4: how well do the zero-API visual cues detect the constructed errors, and how often do they
raise false alarms on the unedited / benign controls?  (Labels are known by construction.)

Signals per control video (absolute: computed without looking at the original):
  dino      ordered patch score V, reversed-time score, order gap, per-panel score, panel coverage
  local     per sample frame, the share of patches whose best match in the aligned panel is weak
            (< 0.5); its peak time and the box of the weak patches at the peak
  motion    longest run of exact duplicates (grey diff < 0.001 at 320x180), residual (flow-warp)
            peak and its time

Pre-registered decision rules (fixed before running; thresholds not tuned on these controls):
  order     flag if order gap < 0 (reversed time matches the storyboard better)
  rank      flag if V of the control ranks last among the 3 unedited candidates of its segment + itself
  static    flag if an exact-duplicate run >= 0.75 s exists
  glitch    flag if the largest flow-warp residual peak exceeds 3 x the clip's 95th percentile;
            time hit if the peak lies inside the edited window (+-0.25 s)
Metrics: per kind, flag rate (hit rate for edited kinds, false-alarm rate for orig / benign),
time-hit rate, region IoU of the local map; threshold-free paired AUC (control vs its own orig).
Run with the vision venv:  python -m probes.r064_detect [--story lovehina]   (R07 stories: records/R07/<story>/)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from m2a_b import motion as M, vision as V
from probes.pools import Pool

B = V.B
OUT = B / "records/R064"
WEAK = 0.5
DUP_EPS, DUP_RUN_S = 0.001, 0.75


def signals(d, path, seg, refs):
    times, frames = V.read_frames(path, 4.0)
    feats = [d(f) for f in frames]
    S = np.array([[V.similarity(f, r, "patch") for r in refs] for f in feats])
    o = V.order_scores(S)
    bounds = [0] + o["cuts"] + [len(frames)]
    weak, boxes = [], []
    for i, f in enumerate(feats):
        m = next(k for k in range(len(refs)) if bounds[k] <= i < bounds[k + 1])
        pm = V.patch_map(f, refs[m])
        mask = pm < WEAK
        weak.append(float(mask.mean()))
        if mask.any():
            ys, xs = np.nonzero(mask)
            rows, cols = f["grid"]
            h, w = frames[i].shape[:2]
            boxes.append([int(xs.min() * w / cols), int(ys.min() * h / rows), int((xs.max() + 1) * w / cols), int((ys.max() + 1) * h / rows)])
        else:
            boxes.append(None)
    allf, fps = V.read_all(path)
    ser = M.pair_series(allf, fps)
    cuts = M.cuts(ser)
    dup = ser["diff"] < DUP_EPS
    run = best = 0
    best_end = 0
    for i, x in enumerate(dup):
        run = run + 1 if x else 0
        if run > best:
            best, best_end = run, i
    res = ser["residual"].copy()
    for i in cuts:
        res[max(0, i - 1):i + 2] = 0
    p95 = float(np.quantile(res, 0.95)) + 1e-6
    pk = int(np.argmax(res))
    wi = int(np.argmax(weak))
    return {"V": o["score"], "reverse": o["reverse"], "order_gap": o["order_gap"], "per_panel": o["per_panel"],
            "coverage": o["coverage"], "weak_series": [round(x, 4) for x in weak], "weak_peak_t": round(times[wi], 3),
            "weak_peak": round(weak[wi], 4), "weak_box": boxes[wi],
            "dup_run_s": round(best / fps, 3), "dup_run_end_t": round((best_end + 1) / fps, 3),
            "res_peak_ratio": round(float(res[pk] / p95), 3), "res_peak_t": round((pk + 1) / fps, 3)}


def iou(a, b):
    if not a or not b:
        return 0.0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u else 0.0


def auc(pos, neg):
    """P(score_pos > score_neg) + 0.5 P(tie)."""
    if not pos or not neg:
        return None
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(s / (len(pos) * len(neg)), 3)


def main():
    import argparse
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--story", default="lovehina")
    story = ap.parse_args().story
    if story != "lovehina":
        OUT = Pool(story).dir
    man = json.loads((OUT / "controls.json").read_text(encoding="utf-8"))
    d = V.Dino("dinov2-small-q", "aspect")
    refs = {seg: [d(p.image) for p in V.storyboard_panels(story, seg)] for seg in (1, 2, 3)}
    sig = {}
    for m in man["controls"]:
        sig[m["id"]] = signals(d, V.ROOT / m["file"], int(m["source"][1]), refs[int(m["source"][1])])
    rows = {}
    for m in man["controls"]:
        s = sig[m["id"]]
        seg = m["source"][1]
        peers = [sig[f"s{seg}c{k}__orig"]["V"] for k in (1, 2, 3) if f"s{seg}c{k}" != m["source"]]
        w = m["window"]
        flags = {"order": s["order_gap"] < 0,
                 "rank": s["V"] < min(peers + [sig[f"{m['source']}__orig"]["V"]]) if m["kind"] != "orig" else s["V"] < min(peers),
                 "static": s["dup_run_s"] >= DUP_RUN_S,
                 "glitch": s["res_peak_ratio"] > 3.0}
        hit_t = None
        if w and m["kind"] == "local_glitch":
            hit_t = {"glitch_time": w[0] - 0.25 <= s["res_peak_t"] <= w[1] + 0.25,
                     "local_time": w[0] - 0.25 <= s["weak_peak_t"] <= w[1] + 0.25,
                     "local_region_iou": round(iou(s["weak_box"], m["region"]), 3)}
        if w and m["kind"] == "freeze":
            hit_t = {"static_time": w[0] - 0.1 <= s["dup_run_end_t"] <= w[1] + 0.1}
        rows[m["id"]] = {"kind": m["kind"], "source": m["source"], "expected_flag": m["expected_flag"], "flags": flags,
                         "any_flag": any(flags.values()), "time": hit_t, "signals": s}
    kinds = man["kinds"]
    summary = {}
    for k in kinds:
        rs = [r for r in rows.values() if r["kind"] == k]
        summary[k] = {"n": len(rs), **{f"flag_{f}": round(np.mean([r["flags"][f] for r in rs]), 3) for f in ("order", "rank", "static", "glitch")},
                      "any_flag": round(np.mean([r["any_flag"] for r in rs]), 3)}
        if k == "local_glitch":
            summary[k]["glitch_time_hit"] = round(np.mean([r["time"]["glitch_time"] for r in rs]), 3)
            summary[k]["local_time_hit"] = round(np.mean([r["time"]["local_time"] for r in rs]), 3)
            summary[k]["local_region_iou_mean"] = round(np.mean([r["time"]["local_region_iou"] for r in rs]), 3)
        if k == "freeze":
            summary[k]["static_time_hit"] = round(np.mean([r["time"]["static_time"] for r in rs]), 3)
        # threshold-free paired comparison with the unedited twin
        o = [sig[f"{r['source']}__orig"] for r in rs]
        c = [r["signals"] for r in rs]
        summary[k]["paired_V_lower"] = round(np.mean([x["V"] < y["V"] for x, y in zip(c, o)]), 3)
        summary[k]["auc_V_drop"] = auc([-x["V"] for x in c], [-y["V"] for y in o])
        summary[k]["auc_order_gap_drop"] = auc([-x["order_gap"] for x in c], [-y["order_gap"] for y in o])
        summary[k]["auc_res_peak"] = auc([x["res_peak_ratio"] for x in c], [y["res_peak_ratio"] for y in o])
        summary[k]["auc_dup_run"] = auc([x["dup_run_s"] for x in c], [y["dup_run_s"] for y in o])
        summary[k]["auc_weak_peak"] = auc([x["weak_peak"] for x in c], [y["weak_peak"] for y in o])
    out = {"rules": {"order": "order_gap < 0", "rank": "V last among the 3 unedited candidates of the segment + itself",
                     "static": f"exact-duplicate run >= {DUP_RUN_S}s (grey diff < {DUP_EPS})", "glitch": "flow-warp residual peak > 3 x p95",
                     "weak_patch": f"patch best cosine < {WEAK}"}, "summary": summary, "rows": rows}
    (OUT / "vision_detect.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for k, v in summary.items():
        print(k, v)


if __name__ == "__main__":
    main()
