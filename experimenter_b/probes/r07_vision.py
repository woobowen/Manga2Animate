"""R07: frozen zero-API visual signals for one story (configuration C2 of R06.2).

  python -m probes.r07_vision --story kick        (vision venv; writes records/R07/<story>/vision.json)

Per split candidate (panels of its segment, from the lossless storyboard, SHA-256 checked):
  V          ordered local (patch) DINOv2 match, 4 fps, >= 2 frames per panel (the ranking score)
  order_gap  V - V(reversed time); < 0 => excluded by the pre-registered prefilter (recorded, not
             interpreted as a story violation)
  cls, unordered, per-panel scores, panel change time, motion summary (diagnostics only)
Per segment: ranking, leading margin, and the 'visually indistinguishable' warning when the margin is
below 2*sqrt(2)*sigma_phase (sigma_phase = 0.0031 measured on the development story; threshold 0.0088).
Per whole clip: ordered alignment to all panels; segment windows for the whole-clip review are cut at
the aligned panel boundaries that separate the segments' panels (frozen rule, no shot-cut heuristics).
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from m2a_b import motion as M, vision as V
from probes.pools import Pool

CONFIG = {"model": "dinov2-small-q", "mode": "aspect", "gray": False, "fps": 4.0, "min_run": 2, "kind": "patch",
          "references": "lossless storyboard crops from plans/segment_inputs.json"}
SIGMA_PHASE = 0.0031
INDISTINGUISHABLE = round(2 * math.sqrt(2) * SIGMA_PHASE, 4)


def clip_scores(d, video, refs, times_frames=None):
    times, frames = times_frames or V.read_frames(video, CONFIG["fps"])
    feats = [d(f) for f in frames]
    out = {"n_frames": len(frames)}
    for kind in ("cls", "patch"):
        S = np.array([[V.similarity(f, r, kind) for r in refs] for f in feats])
        o = V.order_scores(S, CONFIG["min_run"])
        out[kind] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in o.items()}
        out[kind]["cut_t"] = [round(times[c], 3) for c in o["cuts"]]
    return out


def segment_windows(cut_t, clips_per_segment, duration):
    """Whole clip aligned to all panels -> [t0, t1] per segment (boundaries between segment panel groups)."""
    bounds, acc = [0.0], 0
    for n in clips_per_segment[:-1]:
        acc += n
        bounds.append(cut_t[acc - 1])
    bounds.append(duration)
    return [[round(bounds[i], 3), round(bounds[i + 1], 3)] for i in range(len(clips_per_segment))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--story", required=True)
    args = ap.parse_args()
    P = Pool(args.story)
    d = V.Dino(CONFIG["model"], CONFIG["mode"], gray=CONFIG["gray"])
    refs = {seg: [d(p.image) for p in V.storyboard_panels(args.story, seg)] for seg in range(1, P.n + 1)}
    res = {"story": args.story, "config": CONFIG, "model_sha256": V.MODELS[CONFIG["model"]][1],
           "indistinguishable_margin": INDISTINGUISHABLE, "candidates": {}, "segments": {}, "whole": {}}
    cands = P.candidates()
    for c, info in sorted(cands.items()):
        assert V.sha256_file(info["file"]) == info["sha256"], c
        r = clip_scores(d, info["file"], refs[info["seg"]])
        allf, src = V.read_all(info["file"])
        mo = M.summarize(M.pair_series(allf, src))
        r["motion"] = {k: mo[k] for k in ("dynamic_degree", "mean_flow", "longest_static_s", "cuts_t")}
        r["V"], r["order_gap"] = r["patch"]["score"], r["patch"]["order_gap"]
        r["prefilter_excluded"] = r["order_gap"] < 0
        res["candidates"][c] = r
        print(c, round(r["V"], 4), round(r["order_gap"], 3), flush=True)
    for p, col in enumerate(P.positions, 1):
        present = [c for c in col if c in res["candidates"]]
        order = sorted(present, key=lambda c: (-res["candidates"][c]["V"], col.index(c)))
        margin = res["candidates"][order[0]]["V"] - res["candidates"][order[1]]["V"] if len(order) > 1 else None
        res["segments"][p] = {"order": order, "margin": margin,
                              "visually_indistinguishable": margin is not None and margin < INDISTINGUISHABLE}
    all_refs = [d(p.image) for p in V.storyboard_panels(args.story)]
    clips = [len(g["clips"]) for g in P.segin["segments"]]
    for w, path in sorted(P.wholes().items()):
        times, frames = V.read_frames(path, CONFIG["fps"])
        r = clip_scores(d, path, all_refs, (times, frames))
        dur = V.read_all(path)
        r["duration"] = round(len(dur[0]) / dur[1], 4)
        r["segment_windows"] = segment_windows(r["patch"]["cut_t"], clips, r["duration"])
        res["whole"][w] = r
        print(w, r["segment_windows"], flush=True)
    P.dir.mkdir(parents=True, exist_ok=True)
    (P.dir / "vision.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
