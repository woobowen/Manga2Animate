"""R06.2: zero-API visual evaluation of the Love Hina pool, its ablations and its validation.

Run from experimenter_b/ with the vision venv:  python -m probes.r062_vision
Needs numpy / opencv-python-headless / onnxruntime and the pinned model files (see m2a_b/vision.py).

Parts
 1. input check: lossless storyboard crops vs the saved panel files vs the audit's JPEG preview boxes
 2. storyboard matching of the 9 candidates under configurations (audit replica -> proposed default)
    and ablations: reference source, square vs aspect-preserving input, int8 vs fp32, colour vs grey,
    frame-sampling phase; global (CLS) vs local (patch) features; ordered vs unordered vs reversed
 3. multi-panel generalisation: the two 15 s whole clips (6 panels) and four upstream stories
    not used anywhere else in this project (kick / elf3 are holdout stories and are NOT used):
    rank of the true panel order among all 720 orders, alignment cuts vs detected shot cuts
 4. characters: anime face / person detection, CCIP identity vs the storyboard characters,
    identity jumps inside a clip, and across every seam
 5. motion: DIS optical flow summaries and instability windows
Outputs: records/R062/vision.json, records/R062/tables.md, records/R062/assets/*.jpg
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np

from m2a_b import anime as A, motion as M, storyboard as SB, vision as V

B = V.B
ROOT = V.ROOT
OUT = B / "records/R062"
CANDS = [f"s{p}c{k}" for p in (1, 2, 3) for k in (1, 2, 3)]
VIDEO = {c: B / f"media/W02/W02_lovehina_split_seg{c[1]}_c{c[3]}__a1.mp4" for c in CANDS}
WHOLE = {"D01c1": B / "media/W01/W01_D01_ref_c1__a2.mp4", "D01c2": B / "media/W01/W01_D01_ref_c2__a1.mp4"}
VALIDATION = ["dualjustice1", "dualjustice2", "elf2", "mado", "goblin"]
PREVIEW_BOXES = [(29, 63, 458, 395), (474, 63, 902, 395), (920, 63, 1347, 395),
                 (29, 443, 458, 769), (474, 443, 902, 769), (920, 443, 1347, 769)]   # audit.py, x0 y0 x1 y1


def run_hashes():
    out = {}
    for c, p in VIDEO.items():
        rec = json.loads((B / f"records/runs/W02/{p.stem}.json").read_text(encoding="utf-8"))
        assert V.sha256_file(p) == rec["output_hashes"][0], p
        out[c] = rec["output_hashes"][0]
    return out


# ---------------------------------------------------------------- 1. inputs

def preview_panels():
    img = cv2.imread(str(B / "records/R01/assets/lovehina_split_preview.jpg"))
    return [img[y0:y1, x0:x1].copy() for x0, y0, x1, y1 in PREVIEW_BOXES]


def check_inputs():
    lossless = V.storyboard_panels("lovehina")
    prev = preview_panels()
    rows = []
    for p, q in zip(lossless, prev):
        saved = cv2.imread(str(ROOT / f"private_data/inputs/lovehina/panel{p.index}.png"))
        qr = cv2.resize(q, (p.image.shape[1], p.image.shape[0]), interpolation=cv2.INTER_AREA)
        rows.append({"panel": p.index, "box": p.box, "equals_saved_panel_png": bool(saved is not None and saved.shape == p.image.shape
                                                                                   and not np.any(saved != p.image)),
                     "preview_crop_size": list(q.shape[:2]), "preview_mean_abs_diff_0_255": round(float(np.abs(qr.astype(float) - p.image).mean()), 2)})
    return rows


# ---------------------------------------------------------------- 2. matching configurations

CONFIGS = {
    "C0_audit_replica": dict(model="dinov2-small-q", mode="square", refs="preview", gray=False, phase=0.0),
    "C1_lossless_refs": dict(model="dinov2-small-q", mode="square", refs="lossless", gray=False, phase=0.0),
    "C2_default": dict(model="dinov2-small-q", mode="aspect", refs="lossless", gray=False, phase=0.0),
    "C3_fp32": dict(model="dinov2-small", mode="aspect", refs="lossless", gray=False, phase=0.0),
    "C4_grey": dict(model="dinov2-small-q", mode="aspect", refs="lossless", gray=True, phase=0.0),
    "C5_phase_0.125s": dict(model="dinov2-small-q", mode="aspect", refs="lossless", gray=False, phase=0.125),
}


def match_all(cfg, dinos):
    d = dinos.setdefault((cfg["model"], cfg["mode"], cfg["gray"]), V.Dino(cfg["model"], cfg["mode"], gray=cfg["gray"]))
    prev = preview_panels() if cfg["refs"] == "preview" else None
    out = {}
    for c in CANDS:
        seg = int(c[1])
        if prev is not None:
            refs = [d(prev[i - 1]) for i in (2 * seg - 1, 2 * seg)]
            panels = [V.Panel(i, None, prev[i - 1]) for i in (2 * seg - 1, 2 * seg)]
        else:
            panels = V.storyboard_panels("lovehina", seg)
            refs = [d(p.image) for p in panels]
        times, frames = V.read_frames(VIDEO[c], 4.0, start=cfg["phase"])
        feats = [d(f) for f in frames]
        rec = {"n_frames": len(frames)}
        for kind in ("cls", "patch"):
            S = np.array([[V.similarity(f, r, kind) for r in refs] for f in feats])
            o = V.order_scores(S)
            rec[kind] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in o.items()}
            rec[kind]["cut_t"] = round(times[o["cuts"][0]], 3)
        out[c] = rec
    return out


def ranks(scores):
    """{cand: score} -> per position ordering (best first) and the per-segment argmax path."""
    pos = [[c for c in CANDS if c[1] == str(p)] for p in (1, 2, 3)]
    order = [sorted(col, key=lambda c: (-scores[c], c)) for col in pos]
    return {"order": ["".join(x[-1] for x in o) for o in order], "path": "".join(o[0][-1] for o in order),
            "margins": [round(scores[o[0]] - scores[o[1]], 4) for o in order]}


# ---------------------------------------------------------------- 3. multi-panel generalisation

def panel_boxes(story):
    if story == "lovehina":
        return [(p.box, p.image) for p in V.storyboard_panels("lovehina")]
    path = ROOT / f"private_data/m2a_eval/{story}/ours_gemini/storyboard.png"
    img = cv2.imread(str(path))
    boxes = SB.detect_panels(path)
    return [((b["x"], b["y"], b["w"], b["h"]), img[b["y"]:b["y"] + b["h"], b["x"]:b["x"] + b["w"]].copy()) for b in boxes]


def multi_panel(d, video, panels, fps=4.0):
    times, frames = V.read_frames(video, fps)
    feats = [d(f) for f in frames]
    refs = [d(img) for _, img in panels]
    allf, src = V.read_all(video)
    ser = M.pair_series(allf, src)
    shot_cuts = [round((i + 1) / src, 3) for i in M.cuts(ser)]
    res = {"n_panels": len(panels), "n_frames": len(frames), "shot_cuts_t": shot_cuts}
    for kind in ("cls", "patch"):
        S = np.array([[V.similarity(f, r, kind) for r in refs] for f in feats])
        true = V.ordered_align(S)
        perm_scores = []
        for perm in itertools.permutations(range(len(panels))):
            perm_scores.append(V.ordered_align(S[:, list(perm)])["score"])
        rank = 1 + sum(s > true["score"] + 1e-12 for s in perm_scores)
        cut_t = [round(times[c], 3) for c in true["cuts"]]
        near = [min((abs(t - u) for u in shot_cuts), default=99) for t in cut_t]
        res[kind] = {"score": round(true["score"], 4), "rank_of_true_order": rank, "n_orders": len(perm_scores),
                     "reverse": round(V.ordered_align(S[::-1])["score"], 4), "cut_t": cut_t,
                     "cuts_within_0.5s_of_shot_cut": sum(x <= 0.5 for x in near),
                     "per_panel": [round(x, 4) for x in true["per_panel"]]}
    return res


# ---------------------------------------------------------------- 4. characters

def characters(d, det_face, det_person, ccip):
    """Presence, identity vs storyboard, identity jumps inside a shot, identity across seams, and
    DINOv2 similarity restricted to person regions (frame persons vs storyboard persons)."""
    panels = V.storyboard_panels("lovehina")
    pfeat = {p.index: d(p.image) for p in panels}
    ref = []
    for p in panels:
        for b in det_person(p.image):
            ref.append({"panel": p.index, "box": b["box"], "crop": A.crop(p.image, b["box"], 0.05),
                        "idx": V.box_patches(pfeat[p.index], b["box"], p.image.shape)})
    ref_feat = ccip.features([r["crop"] for r in ref]) if ref else np.zeros((0, 768), np.float32)
    out = {"storyboard_persons": [{"panel": r["panel"], "box": r["box"]} for r in ref], "clips": {}}
    tails, heads = {}, {}
    for c in CANDS:
        times, frames = V.read_frames(VIDEO[c], 4.0)
        allf, src = V.read_all(VIDEO[c])
        shot_cut_t = [(i + 1) / src for i in M.cuts(M.pair_series(allf, src))]
        shot = [sum(t >= u - 1e-6 for u in shot_cut_t) for t in times]          # shot id of each sample
        seg = int(c[1])
        pids = (2 * seg - 1, 2 * seg)
        feats_d = [d(f) for f in frames]
        S = np.array([[V.similarity(f, pfeat[i], "patch") for i in pids] for f in feats_d])
        al = V.ordered_align(S)
        bounds = [0] + al["cuts"] + [len(frames)]
        per_frame, crops, owners, region = [], [], [], []
        for fi, fr in enumerate(frames):
            ps = [b for b in det_person(fr) if (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]) > 0.02 * fr.shape[0] * fr.shape[1]]
            fs = det_face(fr)
            m = next(k for k in range(2) if bounds[k] <= fi < bounds[k + 1])
            ridx = np.concatenate([r["idx"] for r in ref if r["panel"] == pids[m]] or [np.array([], int)])
            fidx = np.concatenate([V.box_patches(feats_d[fi], b["box"], fr.shape) for b in ps] or [np.array([], int)])
            rs = V.region_similarity(feats_d[fi], pfeat[pids[m]], np.unique(fidx), np.unique(ridx))
            region.append(rs)
            per_frame.append({"t": round(times[fi], 3), "shot": shot[fi], "panel": pids[m], "persons": len(ps), "faces": len(fs),
                              "boxes": [b["box"] for b in ps], "person_region_sim": None if rs is None else round(rs, 4)})
            for b in ps:
                crops.append(A.crop(fr, b["box"], 0.05))
                owners.append((fi, b["box"]))
        feats = ccip.features(crops) if crops else np.zeros((0, 768), np.float32)
        nref = len(ref_feat)
        diff = ccip.differences(np.vstack([ref_feat, feats])) if len(feats) else np.zeros((nref, nref))
        same_ref = []
        seg_ref = [i for i, r in enumerate(ref) if r["panel"] in pids]
        for j in range(len(feats)):
            dj = [diff[nref + j, i] for i in seg_ref] or [diff[nref + j, i] for i in range(nref)]
            same_ref.append(float(min(dj)))
        jumps = []
        for j, (fi, box) in enumerate(owners):
            if fi == 0 or shot[fi] != shot[fi - 1]:
                continue                                    # a shot cut may legally change who is on screen
            prev = [(k, A.iou(box, b2)) for k, (fk, b2) in enumerate(owners) if fk == fi - 1]
            prev = [x for x in prev if x[1] > 0.3]
            if prev:
                k = max(prev, key=lambda x: x[1])[0]
                dd = float(diff[nref + j, nref + k])
                if dd > ccip.threshold:
                    jumps.append({"t": per_frame[fi]["t"], "box": box, "difference": round(dd, 3)})
        rv = [x for x in region if x is not None]
        out["clips"][c] = {"frames": per_frame, "shot_cuts_t": [round(t, 3) for t in shot_cut_t],
                           "person_crops": len(feats),
                           "match_storyboard_rate": round(float(np.mean([x <= ccip.threshold for x in same_ref])), 3) if same_ref else None,
                           "mean_min_difference": round(float(np.mean(same_ref)), 4) if same_ref else None,
                           "identity_jumps_within_shot": jumps,
                           "person_region_sim": round(float(np.mean(rv)), 4) if rv else None,
                           "person_region_coverage": round(len(rv) / len(region), 3)}
        last = [j for j, (fi, _) in enumerate(owners) if fi == len(frames) - 1]
        first = [j for j, (fi, _) in enumerate(owners) if fi == 0]
        tails[c] = feats[last] if last else None
        heads[c] = feats[first] if first else None
    seams = {}
    for p in (1, 2):
        for a in (1, 2, 3):
            for b in (1, 2, 3):
                ca, cb = f"s{p}c{a}", f"s{p + 1}c{b}"
                ta, hb = tails[ca], heads[cb]
                if ta is None or hb is None:
                    seams[f"{ca}->{cb}"] = {"status": "NO_PERSON_ON_ONE_SIDE"}
                    continue
                dm = ccip.differences(np.vstack([ta, hb]))[: len(ta), len(ta):]
                best = float(dm.min())
                seams[f"{ca}->{cb}"] = {"status": "SAME_CHARACTER_FOUND" if best <= ccip.threshold else "NO_MATCHING_CHARACTER",
                                        "min_difference": round(best, 4), "persons": [len(ta), len(hb)]}
    out["seams"] = seams
    return out


# ---------------------------------------------------------------- 5. motion

def motion_all():
    out = {}
    for c in CANDS:
        frames, src = V.read_all(VIDEO[c])
        ser = M.pair_series(frames, src)
        out[c] = M.summarize(ser)
        out[c]["residual_series"] = [round(x, 5) for x in ser["residual"].tolist()]
    return out


# ---------------------------------------------------------------- evidence images

def heat_sheet(d, cand, times_pick, path):
    seg = int(cand[1])
    panels = V.storyboard_panels("lovehina", seg)
    refs = [d(p.image) for p in panels]
    times, frames = V.read_frames(VIDEO[cand], 4.0)
    S = np.array([[V.similarity(d(f), r, "patch") for r in refs] for f in frames])
    al = V.ordered_align(S)
    bounds = [0] + al["cuts"] + [len(frames)]
    tiles = []
    for t in times_pick:
        i = min(range(len(times)), key=lambda k: abs(times[k] - t))
        m = next(k for k in range(len(panels)) if bounds[k] <= i < bounds[k + 1])
        f = d(frames[i])
        pm = V.patch_map(f, refs[m])
        lo = np.clip((0.75 - pm) / 0.35, 0, 1)                     # low similarity -> hot
        hm = cv2.resize((lo * 255).astype(np.uint8), (frames[i].shape[1], frames[i].shape[0]), interpolation=cv2.INTER_CUBIC)
        col = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
        mix = cv2.addWeighted(frames[i], 0.6, col, 0.4, 0)
        mix = cv2.resize(mix, (480, 270))
        cv2.putText(mix, f"{cand} {times[i]:.2f}s vs panel {panels[m].index}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(mix)
    ref_tiles = [cv2.resize(p.image, (480, 270)) for p in panels]
    for k, rt in enumerate(ref_tiles):
        cv2.putText(rt, f"storyboard panel {panels[k].index}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    row1 = np.hstack(ref_tiles + [np.zeros_like(ref_tiles[0])] * (len(tiles) - len(ref_tiles))) if len(tiles) > len(ref_tiles) else np.hstack(ref_tiles[:len(tiles)])
    sheet = np.vstack([row1, np.hstack(tiles)])
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "assets").mkdir(exist_ok=True)
    res = {"video_sha256": run_hashes(), "inputs": check_inputs(), "models": {k: v[1] for k, v in V.MODELS.items()}}
    dinos = {}
    res["configs"] = {}
    for name, cfg in CONFIGS.items():
        m = match_all(cfg, dinos)
        summ = {}
        for kind in ("cls", "patch"):
            for agg in ("score", "unordered", "reverse"):
                summ[f"{kind}_{agg}"] = ranks({c: m[c][kind][agg] for c in CANDS})
        res["configs"][name] = {"config": cfg, "clips": m, "rankings": summ}
        print(name, {k: v["path"] for k, v in summ.items()}, f"{time.time() - t0:.0f}s", flush=True)
    d = dinos[("dinov2-small-q", "aspect", False)]
    res["multi_panel"] = {}
    for vid, path in WHOLE.items():
        res["multi_panel"][vid] = multi_panel(d, path, panel_boxes("lovehina"))
    for story in VALIDATION:
        pb = panel_boxes(story)
        if len(pb) < 2:
            res["multi_panel"][story] = {"status": "PANEL_DETECTION_FAILED", "n_panels": len(pb)}
            continue
        res["multi_panel"][story] = multi_panel(d, ROOT / f"private_data/m2a_eval/{story}/ours_gemini/video_seedance2.mp4", pb)
    print("multi-panel", {k: (v.get("patch") or {}).get("rank_of_true_order") for k, v in res["multi_panel"].items()}, flush=True)
    res["characters"] = characters(d, A.Detector("face"), A.Detector("person"), A.CCIP())
    print("characters", {c: (v["match_storyboard_rate"], len(v["identity_jumps_within_shot"]), v["person_region_sim"]) for c, v in res["characters"]["clips"].items()}, flush=True)
    print("seams", {k: v["status"][:4] for k, v in res["characters"]["seams"].items()}, flush=True)
    res["motion"] = motion_all()
    print("motion", {c: (round(v["dynamic_degree"], 2), v["longest_static_s"], round(v["instability_max_z"], 1)) for c, v in res["motion"].items()}, flush=True)
    heat_sheet(d, "s1c2", [0.5, 2.0, 3.0, 3.75], OUT / "assets/heat_s1c2.jpg")
    heat_sheet(d, "s1c3", [0.5, 2.0, 3.0, 3.75], OUT / "assets/heat_s1c3.jpg")
    heat_sheet(d, "s1c1", [0.5, 2.0, 3.0, 3.75], OUT / "assets/heat_s1c1.jpg")
    (OUT / "vision.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
