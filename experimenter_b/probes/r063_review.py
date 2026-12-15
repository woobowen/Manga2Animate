"""R06.3: improved multimodal review (free school API, no video cost).

J4 'observe then compare': stage A sees only the frames (no manga / storyboard / facts) and writes
an observation record with anomalies (time, 3x3 region, evidence); stage B is J3 plus rules that make
the frames and that record the evidence, with references shown last and only as 'what should
happen'.  Same P2 frames as J2 / J3, so differences come from the prompt protocol.

L1 local re-review: windows flagged by the DINOv2 weak-patch map (R06.2) are re-reviewed with dense
frames (8 fps, +-0.25 s), two context frames and enlarged crops of the flagged box; the model first
describes, then decides DEFECT / LEGAL / UNSURE.  The prompt says automatic flags are often false.

Parts (each cached and resumable; run from experimenter_b/ with ECNU_API_KEY and the vision venv):
  --part j4        9 candidates x samples u1-u3                      (54 calls)
  --part local     9 candidates x top-2 windows x 2 samples           (36 calls)
  --part controls  72 constructed controls x (J3 + J4) x 1 sample     (216 calls)
  --part ctl_local local re-review of glitch / orig / benign windows  (36 calls)
Outputs: records/R063/*.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from m2a_b import judge, media, vision as V
from probes import r04_score_pool as P

B = V.B
OUT = B / "records/R063"
WORK = V.ROOT / "private_data/review/R063"
CANDS = [f"s{p}c{k}" for p in (1, 2, 3) for k in (1, 2, 3)]
REGIONS = [["左上", "上中", "右上"], ["左中", "中心", "右中"], ["左下", "下中", "右下"]]


def dump(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def required(seg):
    return [f["id"] for f in P.STORY["segments"][seg - 1]["required"]]


def usage_row(rec, **meta):
    return {**meta, "key": rec["key"], "cached": rec["cached"], "elapsed_s": rec["elapsed_s"], "usage": rec.get("usage"),
            "returned_model": rec.get("returned_model"), "parse_error": rec.get("error")}


# ---------------------------------------------------------------- J4

def j4_chain(uid, seg, frames, sample, tag_prefix):
    obs_msgs = judge.observe_messages(frames)
    a = P.JUDGE.ask(obs_msgs, f"{tag_prefix}/J4-observe/{uid}/{sample}", {"unit": uid, "stage": "observe"},
                    prompt_variant="J4-observe", sample_id=sample, facts_version=P.FACTS_VERSION)
    obs = a.get("parsed") or {"note": "observation unavailable (parse error)"}
    msgs = judge.compare_messages(f"lovehina-{uid}", P.STORY["segments"][seg - 1], P.MANGA, P.SEG_IMG[seg], frames, obs)
    b = P.JUDGE.ask(msgs, f"{tag_prefix}/J4/{uid}/{sample}", {"unit": uid, "stage": "compare"},
                    prompt_variant="J4", sample_id=sample, facts_version=P.FACTS_VERSION)
    times = [f["t"] for f in frames]
    summ = judge.summarize_segment(b["parsed"], required(seg), times) if "parsed" in b else None
    return {"unit": uid, "sample": sample, "seg": seg,
            "observe": usage_row(a), "compare": usage_row(b),
            "observation": judge.summarize_observation(a.get("parsed")),
            "summary": summ, "defects": judge.summarize_defects(b.get("parsed")) if "parsed" in b else None}


def j3_one(uid, seg, frames, sample, tag_prefix):
    msgs = judge.segment_messages(f"lovehina-{uid}", P.STORY["segments"][seg - 1], P.MANGA, P.SEG_IMG[seg], frames, variant="J3")
    r = P.JUDGE.ask(msgs, f"{tag_prefix}/J3/{uid}/{sample}", {"unit": uid}, prompt_variant="J3", sample_id=sample,
                    facts_version=P.FACTS_VERSION)
    times = [f["t"] for f in frames]
    return {"unit": uid, "sample": sample, "seg": seg, "call": usage_row(r),
            "summary": judge.summarize_segment(r["parsed"], required(seg), times) if "parsed" in r else None}


def pmap(fn, jobs, workers=3):          # ECNU ecnu-max: max_concurrency 3 per key (HTTP 429 above)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda j: fn(*j), jobs))


def part_j4():
    segs, _ = P.units(P.candidates())
    jobs = [(u, segs[u]["seg"], segs[u]["frames"], f"u{i}", "R063") for u in CANDS for i in (1, 2, 3)]
    rows = pmap(j4_chain, jobs)
    dump("j4_rows.json", {"prompt": "J4 (observe -> compare)", "frames": "P2 (same as J2/J3)", "rows": rows})
    return rows


# ---------------------------------------------------------------- L1 local windows

def weak_windows(cand, k=2, min_gap=0.75):
    vj = json.loads((B / "records/R062/vision.json").read_text(encoding="utf-8"))
    return None if cand not in vj["configs"]["C2_default"]["clips"] else vj


def weak_series(path, seg, d, refs, box_mode="union"):
    """Per sampled frame: share of weak patches (best cosine < 0.5 in the aligned panel) and a box.
    box_mode 'union' (L1, R06.3): bounding box of all weak patches -- often nearly the whole frame;
    'component' (L1b, R07): bounding box of the largest 4-connected weak region (8 x 8 patch grid)."""
    times, frames = V.read_frames(path, 4.0)
    feats = [d(f) for f in frames]
    S = np.array([[V.similarity(f, r, "patch") for r in refs] for f in feats])
    al = V.ordered_align(S)
    bounds = [0] + al["cuts"] + [len(frames)]
    rows = []
    for i, f in enumerate(feats):
        m = next(k for k in range(len(refs)) if bounds[k] <= i < bounds[k + 1])
        pm = V.patch_map(f, refs[m])
        mask = pm < 0.5
        box, comp = None, 0.0
        if mask.any():
            gr, gc = f["grid"]
            h, w = frames[i].shape[:2]
            if box_mode == "component":
                n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
                j = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                x, y, bw, bh, area = stats[j]
                box = [int(x * w / gc), int(y * h / gr), int((x + bw) * w / gc), int((y + bh) * h / gr)]
                comp = float(area) / mask.size
            else:
                ys, xs = np.nonzero(mask)
                box = [int(xs.min() * w / gc), int(ys.min() * h / gr), int((xs.max() + 1) * w / gc), int((ys.max() + 1) * h / gr)]
        rows.append({"t": times[i], "weak": float(mask.mean()), "component": comp, "box": box, "panel": m})
    return rows


def pick_windows(series, k=2, min_gap=0.75, key="weak"):
    out = []
    for r in sorted(series, key=lambda r: -r[key]):
        if r["box"] is None or r["weak"] <= 0:
            continue
        if all(abs(r["t"] - o["t"]) >= min_gap for o in out):
            out.append(r)
        if len(out) >= k:
            break
    return out


def pick_per_panel(series, key="component"):
    """L1b: one window per storyboard panel run -- the sample with the largest weak component."""
    out = []
    for m in sorted({r["panel"] for r in series}):
        rows = [r for r in series if r["panel"] == m and r["box"] is not None and r[key] > 0]
        if rows:
            out.append(max(rows, key=lambda r: r[key]))
    return out


def region_text(box, shape):
    h, w = shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    g = REGIONS[min(2, int(3 * cy / h))][min(2, int(3 * cx / w))]
    return f"中心约在{g}，像素框 x {box[0]}–{box[2]}，y {box[1]}–{box[3]}（画面 {w}x{h}）"


def window_frames(path, uid, t, box):
    """Dense frames 8 fps in [t-0.25, t+0.25], context at t-0.75 / t+0.75, crops of the box (+25 %)."""
    info = media.probe(path)
    fps, n = info["fps"], info["n_frames"]
    ts = sorted({round(x, 4) for x in [t - 0.75] + [t - 0.25 + i * 0.125 for i in range(5)] + [t + 0.75]
                 if 0 <= x <= (n - 1) / fps})
    picks = [{"index": int(round(x * fps)), "t": round(int(round(x * fps)) / fps, 4), "why": "local"} for x in ts]
    d = WORK / "frames" / uid / f"w{t:.2f}"
    frames = media.extract_frames(path, picks, d)
    crops = []
    if box:
        h, w = info["height"], info["width"]
        bw, bh = box[2] - box[0], box[3] - box[1]
        x0, y0 = max(0, int(box[0] - 0.25 * bw)), max(0, int(box[1] - 0.25 * bh))
        x1, y1 = min(w, int(box[2] + 0.25 * bw)), min(h, int(box[3] + 0.25 * bh))
        cap = cv2.VideoCapture(str(path))
        for fr in frames[1:-1]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr["index"])
            ok, img = cap.read()
            if not ok:
                continue
            cp = img[y0:y1, x0:x1]
            s = 360 / max(cp.shape[:2])
            cp = cv2.resize(cp, (int(cp.shape[1] * s), int(cp.shape[0] * s)))
            f = d / f"crop_{fr['index']:04d}.jpg"
            cv2.imwrite(str(f), cp, [cv2.IMWRITE_JPEG_QUALITY, 90])
            crops.append({"t": fr["t"], "file": str(f)})
        cap.release()
    return frames, crops


def local_one(uid, seg, path, win, sample, tag_prefix, variant="L1"):
    info = media.probe(path)
    frames, crops = window_frames(path, uid, win["t"], win["box"])
    rt = region_text(win["box"], (info["height"], info["width"])) if win["box"] else "整帧"
    w = (max(0.0, win["t"] - 0.25), win["t"] + 0.25)
    msgs = judge.local_messages(f"lovehina-{uid}", P.SEG_IMG[seg], frames, crops, w, rt, variant=variant)
    tag = f"{tag_prefix}/{variant}/{uid}/{win['t']:.2f}/{sample}"
    r = P.JUDGE.ask(msgs, tag, {"unit": uid, "t": win["t"]}, prompt_variant=variant, sample_id=sample, facts_version=P.FACTS_VERSION)
    return {"unit": uid, "seg": seg, "variant": variant, "window_t": round(win["t"], 3), "weak": round(win["weak"], 4), "box": win["box"],
            "sample": sample, "call": usage_row(r), "summary": judge.summarize_local(r.get("parsed")) if "parsed" in r else None}


def dino_refs():
    d = V.Dino("dinov2-small-q", "aspect")
    return d, {seg: [d(p.image) for p in V.storyboard_panels("lovehina", seg)] for seg in (1, 2, 3)}


def part_local():
    cands = P.candidates()
    d, refs = dino_refs()
    jobs = []
    wins = {}
    for u in CANDS:
        seg = int(u[1])
        ser = weak_series(cands[u]["file"], seg, d, refs[seg])
        wins[u] = pick_windows(ser)
        jobs += [(u, seg, cands[u]["file"], w, f"v{i}", "R063") for w in wins[u] for i in (1, 2)]
    rows = pmap(local_one, jobs)
    dump("local_rows.json", {"prompt": "L1", "window_source": "DINOv2 weak-patch share peaks (patch cos < 0.5), top 2, >= 0.75 s apart",
                             "windows": {u: [{"t": w["t"], "weak": w["weak"], "box": w["box"]} for w in ws] for u, ws in wins.items()},
                             "rows": rows})
    return rows


# ---------------------------------------------------------------- SPEC: blind observation vs script specs

SPEC_RE = r"[Ee]xact(?:ly)? quantit[^.]*\.|[Oo]ne pair of [^.]*\.|[Ee]xactly (?:one|two|three|four)[^.]*\."


def script_specs(seg, story="lovehina"):
    """Verbatim quantity / material sentences of the segment's clips in the upstream script."""
    import re
    seginfo = next(g for g in json.loads((B / "plans/segment_inputs.json").read_text(encoding="utf-8"))["stories"]
                   if g["story"] == story)
    script = json.loads((V.ROOT / seginfo["script"]["path"]).read_text(encoding="utf-8"))
    clips = next(g for g in seginfo["segments"] if g["segment"] == seg)["clips"]
    out = []
    for c in script["clips"]:
        if c["id"] in clips:
            t = c.get("environment", "") + " " + c.get("description", "")
            out += [f"clip {c['id']}: " + m.group(0) for m in re.finditer(SPEC_RE, t)]
    return out


def spec_one(uid, seg, observe_key, sample, tag_prefix):
    obs = json.loads((B / "records/judge_cache" / f"{observe_key}.json").read_text(encoding="utf-8")).get("parsed")
    specs = script_specs(seg)
    if obs is None or not specs:
        return {"unit": uid, "sample": sample, "seg": seg, "specs": specs, "call": None, "summary": None,
                "note": "no observation" if obs is None else "no spec sentence"}
    shots = {"shots": obs.get("shots", [])}                     # the record of what is visible (anomaly list not needed)
    r = P.JUDGE.ask(judge.spec_messages(specs, shots), f"{tag_prefix}/SPEC/{uid}/{sample}", {"unit": uid},
                    prompt_variant="SPEC", sample_id=sample, facts_version=P.FACTS_VERSION)
    return {"unit": uid, "sample": sample, "seg": seg, "specs": specs, "call": usage_row(r),
            "summary": judge.summarize_spec(r.get("parsed")) if "parsed" in r else None}


def part_spec():
    rows = json.loads((OUT / "j4_rows.json").read_text(encoding="utf-8"))["rows"]
    out = pmap(spec_one, [(r["unit"], r["seg"], r["observe"]["key"], r["sample"], "R063") for r in rows])
    dump("spec_rows.json", {"rule": "candidate flagged when a strict majority of its observation samples yield >= 1 CONTRADICT "
                                    "with a verbatim quote (fixed before running)", "rows": out})
    return out


# ---------------------------------------------------------------- controls

def control_frames(m):
    path = V.ROOT / m["file"]
    an = P.analyse(path)
    return P.unit_frames(f"ctl_{m['id']}", path, an, media.PLAN_2FPS_DENSE)


def part_controls():
    man = json.loads((B / "records/R064/controls.json").read_text(encoding="utf-8"))["controls"]
    frames = {m["id"]: control_frames(m) for m in man}
    j3 = pmap(j3_one, [(m["id"], int(m["source"][1]), frames[m["id"]], "k1", "R063ctl") for m in man])
    j4 = pmap(j4_chain, [(m["id"], int(m["source"][1]), frames[m["id"]], "k1", "R063ctl") for m in man])
    dump("controls_rows.json", {"J3": j3, "J4": j4})
    return j3, j4


def part_local_b():
    """L1b on the development story (R07, before the holdout stories): originals (2 windows x 2 samples)
    and the glitch / orig / benign controls (1 window x 1 sample).  Windows: largest weak component."""
    cands = P.candidates()
    d, refs = dino_refs()
    man = json.loads((B / "records/R064/controls.json").read_text(encoding="utf-8"))["controls"]
    jobs, wins = [], {}
    for u in CANDS:
        seg = int(u[1])
        wins[u] = pick_per_panel(weak_series(cands[u]["file"], seg, d, refs[seg], "component"))
        jobs += [(u, seg, cands[u]["file"], w, f"v{i}", "R07dev", "L1b") for w in wins[u] for i in (1, 2)]
    for m in man:
        if m["kind"] in ("local_glitch", "orig", "benign_zoom", "benign_crf32"):
            seg = int(m["source"][1])
            w = pick_windows(weak_series(V.ROOT / m["file"], seg, d, refs[seg], "component"), k=1, key="component")   # 1 window, as L1
            if w:
                wins[m["id"]] = w
                jobs.append((m["id"], seg, V.ROOT / m["file"], w[0], "k1", "R07devctl", "L1b"))
    rows = pmap(local_one, jobs)
    dump("local_b_rows.json", {"prompt": "L1b", "window_source": "originals: per storyboard panel run, the sample with the largest 4-connected weak region (patch cos < 0.5); controls: top-1 by that area",
                               "windows": {u: [{"t": w["t"], "component": w["component"], "box": w["box"]} for w in ws] for u, ws in wins.items()},
                               "rows": rows})
    return rows


def part_ctl_spec():
    cr = json.loads((OUT / "controls_rows.json").read_text(encoding="utf-8"))["J4"]
    out = pmap(spec_one, [(r["unit"], r["seg"], r["observe"]["key"], r["sample"], "R063ctl") for r in cr])
    dump("controls_spec_rows.json", {"rows": out})
    return out


def part_ctl_local():
    man = json.loads((B / "records/R064/controls.json").read_text(encoding="utf-8"))["controls"]
    d, refs = dino_refs()
    jobs = []
    for m in man:
        if m["kind"] not in ("local_glitch", "orig", "benign_zoom", "benign_crf32"):
            continue
        seg = int(m["source"][1])
        ser = weak_series(V.ROOT / m["file"], seg, d, refs[seg])
        w = pick_windows(ser, k=1)
        if w:
            jobs.append((m["id"], seg, V.ROOT / m["file"], w[0], "k1", "R063ctl"))
    rows = pmap(local_one, jobs)
    dump("controls_local_rows.json", {"rows": rows})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=["j4", "local", "controls", "ctl_local"])
    args = ap.parse_args()
    for part in args.part:
        rows = {"j4": part_j4, "local": part_local, "controls": part_controls, "ctl_local": part_ctl_local,
                "spec": part_spec, "ctl_spec": part_ctl_spec, "local_b": part_local_b}[part]()
        print(part, "done", flush=True)


if __name__ == "__main__":
    main()
