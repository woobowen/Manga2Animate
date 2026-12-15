"""R02: calibrate the automatic reviewer on existing Love Hina whole clips (no video cost).

Run from experimenter_b/ with ECNU_API_KEY set:
    python3 -m probes.r02_review_calibration [--dry-run] [--only STEP ...]

Material: D01 c1 and c2 (Seedance 2.0 mini, ours) and the paper's standard-model
video.  Each whole clip is cut at its detected shot changes into three pseudo
segments that match the story_facts segments (panels 1-2, 3-4, 5-6).  These are
windows of one continuous generation, NOT split generations, and every output is
labelled WHOLE_CLIP_WINDOWS.

Steps
  segments   segment QA, sampling P1 (1 fps) vs P2 (2 fps + first/last + 8 fps key windows)
  controls   negative controls on c1/P2: shuffled frame order, key windows removed,
             questions of another segment; plus three repeated calls for stability
  seams      seam QA on all 18 cross-candidate pairs of the constructed 3x3 pool
  pairs      whole-film comparison c1-vs-c2 and c1-vs-paper, each in both X/Y orders
  embed      embedding proxies (panel/text alignment, frame consistency, seam similarity)
  objective  motion / near-static / cut / audio profiles
  pool       constructed 3x3 pool from the reviews -> selector + lazy replay, splice the DP path
Outputs go to records/R02/ (JSON + sheets); frames and spliced video to private_data/review/R02/.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from m2a_b import embed, judge, media, selector

B = Path(__file__).resolve().parents[1]
ROOT = B.parent
OUT = B / "records/R02"
WORK = ROOT / "private_data/review/R02"
FACTS = json.loads((B / "plans/story_facts.json").read_text(encoding="utf-8"))
STORY = [s for s in FACTS["stories"] if s["id"] == "lovehina"][0]
MANGA = [ROOT / "private_data/m2a_eval/lovehina/manga/lovehina_manga.jpg"]
SEGIN = json.loads((B / "plans/segment_inputs.json").read_text(encoding="utf-8"))
LH_IN = [s for s in SEGIN["stories"] if s["story"] == "lovehina"][0]
SEG_IMG = {s["segment"]: ROOT / s["image"]["path"] for s in LH_IN["segments"]}
PANEL = {k: ROOT / f"private_data/inputs/lovehina/panel{k}.png" for k in range(1, 7)}
SCRIPT = json.loads((ROOT / "private_data/m2a_eval/lovehina/ours_gemini/script.json").read_text(encoding="utf-8"))
VIDEOS = {
    "c1": B / "media/W01/W01_D01_ref_c1__a2.mp4",
    "c2": B / "media/W01/W01_D01_ref_c2__a1.mp4",
    "paper": ROOT / "private_data/m2a_eval/lovehina/ours_gemini/video_seedance2.mp4",
}
PLANS = {"P1": media.PLAN_1FPS, "P2": media.PLAN_2FPS_DENSE}
JUDGE = judge.Judge(cache_dir=B / "records/judge_cache", call_log=B / "records/review_calls.jsonl")
EMB = embed.Embedder(cache_dir=ROOT / "private_data/review/embed_cache", call_log=B / "records/embed_calls.jsonl")


def dump(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- windows & frames

def analyse(vid):
    path = VIDEOS[vid]
    info = media.probe(path)
    prof = media.motion_profile(path)
    cuts = media.detect_cuts(prof, info["fps"])
    if len(cuts) != 5:
        raise SystemExit(f"{vid}: expected 5 cuts (6 panels), got {len(cuts)}: {cuts}")
    end = info["n_frames"] / info["fps"]
    b = [0.0, cuts[1]["t"], cuts[3]["t"], end]
    windows = {1: (b[0], b[1]), 2: (b[1], b[2]), 3: (b[2], b[3])}
    inner = {1: cuts[0]["t"], 2: cuts[2]["t"], 3: cuts[4]["t"]}
    return {"info": info, "profile": prof, "cuts": cuts, "windows": windows, "inner_cut": inner}


def key_times(an, seg, n_peaks=2, sep=0.5):
    """Unified rule: the internal shot change of the unit + the strongest motion peaks."""
    fps = an["info"]["fps"]
    t0, t1 = an["windows"][seg]
    keys = [an["inner_cut"][seg]]
    cut_frames = {c["frame"] for c in an["cuts"]}
    cand = []
    for k, d in enumerate(an["profile"]["d"]):
        t = (k + 1) / fps
        if t0 + 0.1 <= t <= t1 - 0.1 and all(abs(k + 1 - cf) > 2 for cf in cut_frames):
            cand.append((d, t))
    for d, t in sorted(cand, reverse=True):
        if len(keys) >= 1 + n_peaks:
            break
        if all(abs(t - kt) >= sep for kt in keys):
            keys.append(round(t, 4))
    return sorted(keys)


def frames_for(vid, an, seg, plan_name):
    plan = PLANS[plan_name]
    picks = media.plan_indices(an["info"]["n_frames"], an["info"]["fps"], plan,
                               key_times=key_times(an, seg) if plan.dense_fps else (), window=an["windows"][seg])
    return media.extract_frames(VIDEOS[vid], picks, WORK / "frames" / vid / f"seg{seg}" / plan_name)


def seam_frames(vid, an, seg, side):
    """side='tail': last 0.75 s of the unit at 8 fps; side='head': first 0.75 s."""
    plan = media.PLAN_SEAM_TAIL if side == "tail" else media.PLAN_SEAM_HEAD
    picks = media.plan_indices(an["info"]["n_frames"], an["info"]["fps"], plan, window=an["windows"][seg])
    return media.extract_frames(VIDEOS[vid], picks, WORK / "frames" / vid / f"seg{seg}" / plan.name)


# ---------------------------------------------------------------- steps

def run_calls(jobs, workers=3):
    """jobs: list of (tag, messages, meta) -> list of records, in order."""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(JUDGE.ask, m, tag, meta) for tag, m, meta in jobs]
        return [f.result() for f in futs]


def step_segments(an_all, dry):
    jobs, index = [], []
    for vid, an in an_all.items():
        for seg in (1, 2, 3):
            segment = STORY["segments"][seg - 1]
            for pn in PLANS:
                frames = frames_for(vid, an, seg, pn)
                uid = f"lovehina-{vid}-seg{seg}"
                msgs = judge.segment_messages(uid, segment, MANGA, SEG_IMG[seg], frames)
                meta = {"step": "segments", "video": vid, "segment": seg, "plan": pn, "n_frames": len(frames),
                        "frame_times": [f["t"] for f in frames], "key_times": key_times(an, seg)}
                jobs.append((f"R02/segment/{vid}/seg{seg}/{pn}", msgs, meta))
                index.append(meta)
    print("segment calls:", len(jobs), "images:", sum(m["n_frames"] + 2 for m in index))
    if dry:
        return None
    recs = run_calls(jobs)
    rows = []
    for meta, rec in zip(index, recs):
        seg = STORY["segments"][meta["segment"] - 1]
        req = [f["id"] for f in seg["required"]]
        summ = judge.summarize_segment(rec.get("parsed", {}), req, meta["frame_times"]) if "parsed" in rec else None
        rows.append({**meta, "key": rec["key"], "cached": rec["cached"], "elapsed_s": rec["elapsed_s"],
                     "usage": rec.get("usage"), "returned_model": rec.get("returned_model"),
                     "parse_error": rec.get("error"), "summary": summ})
    dump("segments.json", rows)
    return rows


def step_controls(an_all, dry):
    an = an_all["c1"]
    jobs = []
    for seg in (1, 2, 3):
        segment = STORY["segments"][seg - 1]
        frames = frames_for("c1", an, seg, "P2")
        times = [f["t"] for f in frames]
        rng = random.Random(seg)
        perm = frames[:]
        while [f["t"] for f in perm] == times:
            rng.shuffle(perm)
        shuffled = [{"t": t, "file": f["file"]} for t, f in zip(times, perm)]
        keys = key_times(an, seg)
        dropped = [f for f in frames if all(abs(f["t"] - k) > 0.5 for k in keys)]
        uid = f"lovehina-c1-seg{seg}"
        jobs.append((f"R02/control/shuffle/seg{seg}", judge.segment_messages(uid, segment, MANGA, SEG_IMG[seg], shuffled),
                     {"step": "controls", "control": "shuffle", "segment": seg, "frame_times": times, "n_frames": len(frames)}))
        jobs.append((f"R02/control/drop_key/seg{seg}", judge.segment_messages(uid, segment, MANGA, SEG_IMG[seg], dropped),
                     {"step": "controls", "control": "drop_key", "segment": seg, "frame_times": [f["t"] for f in dropped],
                      "n_frames": len(dropped), "dropped_around": keys}))
        jobs.append((f"R02/control/repeat/seg{seg}", judge.segment_messages(uid, segment, MANGA, SEG_IMG[seg], frames),
                     {"step": "controls", "control": "repeat", "segment": seg, "frame_times": times, "n_frames": len(frames)}))
    for q_seg, f_seg in ((2, 1), (3, 2)):
        segment = STORY["segments"][q_seg - 1]
        frames = frames_for("c1", an, f_seg, "P2")
        jobs.append((f"R02/control/mismatch/q{q_seg}_f{f_seg}",
                     judge.segment_messages(f"lovehina-c1-seg{q_seg}", segment, MANGA, SEG_IMG[q_seg], frames),
                     {"step": "controls", "control": "mismatch", "segment": q_seg, "frames_from": f_seg,
                      "frame_times": [f["t"] for f in frames], "n_frames": len(frames)}))
    print("control calls:", len(jobs))
    if dry:
        return None
    recs = run_calls(jobs)
    rows = []
    for (tag, _, meta), rec in zip(jobs, recs):
        seg = STORY["segments"][meta["segment"] - 1]
        req = [f["id"] for f in seg["required"]]
        summ = judge.summarize_segment(rec.get("parsed", {}), req, meta["frame_times"]) if "parsed" in rec else None
        rows.append({**meta, "tag": tag, "key": rec["key"], "cached": rec["cached"], "elapsed_s": rec["elapsed_s"],
                     "usage": rec.get("usage"), "parse_error": rec.get("error"), "summary": summ})
    dump("controls.json", rows)
    return rows


def step_seams(an_all, dry):
    jobs = []
    for s_from in (1, 2):
        seam = STORY["seams"][s_from - 1]
        for va, ana in an_all.items():
            tail = seam_frames(va, ana, s_from, "tail")
            for vb, anb in an_all.items():
                head = seam_frames(vb, anb, s_from + 1, "head")
                sid = f"lovehina-seam{s_from}{s_from + 1}-{va}-{vb}"
                msgs = judge.seam_messages(sid, seam, MANGA, [SEG_IMG[s_from], SEG_IMG[s_from + 1]], tail, head)
                jobs.append((f"R02/seam/{s_from}{s_from + 1}/{va}->{vb}", msgs,
                             {"step": "seams", "from_seg": s_from, "a": va, "b": vb, "same_video": va == vb,
                              "frame_times": [f["t"] for f in tail] + [f["t"] for f in head],
                              "tail_files": [f["file"] for f in tail], "head_files": [f["file"] for f in head]}))
    print("seam calls:", len(jobs))
    if dry:
        return None
    recs = run_calls(jobs)
    rows = []
    for (tag, _, meta), rec in zip(jobs, recs):
        summ = judge.summarize_seam(rec.get("parsed", {}), meta["frame_times"]) if "parsed" in rec else None
        rows.append({**meta, "tag": tag, "key": rec["key"], "cached": rec["cached"], "elapsed_s": rec["elapsed_s"],
                     "usage": rec.get("usage"), "parse_error": rec.get("error"), "summary": summ,
                     "raw_items": rec.get("parsed", {}).get("items") if "parsed" in rec else None})
    dump("seams.json", rows)
    return rows


def step_pairs(an_all, dry):
    whole = {}
    for vid, an in an_all.items():
        picks = media.plan_indices(an["info"]["n_frames"], an["info"]["fps"], media.PLAN_1FPS)
        whole[vid] = media.extract_frames(VIDEOS[vid], picks, WORK / "frames" / vid / "whole_P1")
    jobs = []
    for x, y in (("c1", "c2"), ("c2", "c1"), ("c1", "paper"), ("paper", "c1")):
        jobs.append((f"R02/pair/{x}-vs-{y}", judge.pair_messages(STORY, MANGA, whole[x], whole[y]),
                     {"step": "pairs", "X": x, "Y": y}))
    print("pair calls:", len(jobs))
    if dry:
        return None
    recs = run_calls(jobs)
    rows = []
    for (tag, _, meta), rec in zip(jobs, recs):
        rows.append({**meta, "tag": tag, "key": rec["key"], "cached": rec["cached"], "elapsed_s": rec["elapsed_s"],
                     "usage": rec.get("usage"), "parse_error": rec.get("error"),
                     "summary": judge.summarize_pair(rec["parsed"]) if "parsed" in rec else None,
                     "reason": rec.get("parsed", {}).get("reason") if "parsed" in rec else None})
    dump("pairs.json", rows)
    return rows


def step_embed(an_all, dry):
    if dry:
        print("embed: frames P1 per segment + seam ends")
        return None
    texts = {c["id"]: c["description"] for c in SCRIPT["clips"]}
    rows = []
    for vid, an in an_all.items():
        for seg in (1, 2, 3):
            frames = frames_for(vid, an, seg, "P1")
            clips = STORY["segments"][seg - 1]["script_clips"]
            vecs = EMB.vectors([{"image": f["file"]} for f in frames])
            pv = EMB.vectors([{"image": str(PANEL[c])} for c in clips])
            tv = EMB.vectors([{"text": texts[c]} for c in clips])
            rows.append({"video": vid, "segment": seg, "n_frames": len(frames),
                         "panel_alignment": embed.mean(max(embed.cosine(p, v) for p in pv) for v in vecs),
                         "text_alignment": embed.mean(max(embed.cosine(t, v) for v in vecs) for t in tv),
                         "frame_consistency": embed.mean(embed.cosine(a, b) for a, b in zip(vecs, vecs[1:]))})
    seams = []
    for s_from in (1, 2):
        for va, ana in an_all.items():
            tail = seam_frames(va, ana, s_from, "tail")
            for vb, anb in an_all.items():
                head = seam_frames(vb, anb, s_from + 1, "head")
                seams.append({"from_seg": s_from, "a": va, "b": vb, "same_video": va == vb,
                              "seam_similarity": embed.seam_similarity(EMB, [f["file"] for f in tail], [f["file"] for f in head])})
    dump("embed.json", {"units": rows, "seams": seams})
    return rows


def step_objective(an_all, dry):
    rows = []
    for vid, an in an_all.items():
        fps = an["info"]["fps"]
        aud = media.audio_profile(VIDEOS[vid])
        st_all = media.static_summary(an["profile"], fps, an["cuts"], thresh=0.002)
        segs = []
        for seg, (t0, t1) in an["windows"].items():
            k0, k1 = int(round(t0 * fps)), int(round(t1 * fps)) - 1
            sub = {"d": an["profile"]["d"][k0:k1], "hist": an["profile"]["hist"][k0:k1]}
            cuts = [{**c, "frame": c["frame"] - k0} for c in an["cuts"] if k0 < c["frame"] <= k1]
            st = media.static_summary(sub, fps, cuts, thresh=0.002)
            segs.append({"segment": seg, "window": [t0, t1], "static_ratio": st["static_ratio"],
                         "longest_static_s": st["longest_static_s"], "mean_motion": st["mean_motion"],
                         "audio_level_db": media.level_at(aud, t0, t1)})
        rows.append({"video": vid, "sha256": media.sha256(VIDEOS[vid]), "info": an["info"],
                     "cuts": an["cuts"], "windows": an["windows"], "static_whole": st_all,
                     "audio_active_ratio": aud["active_ratio"] if aud else None,
                     "audio_longest_quiet": [aud["longest_quiet_s"], aud["longest_quiet_at"]] if aud else None,
                     "segments": segs})
    dump("objective.json", rows)
    return rows


def step_pool(an_all, dry):
    segs = json.loads((OUT / "segments.json").read_text(encoding="utf-8"))
    seams = json.loads((OUT / "seams.json").read_text(encoding="utf-8"))
    q = {(r["video"], r["segment"]): r["summary"] for r in segs if r["plan"] == "P2"}
    positions = []
    for seg in (1, 2, 3):
        cands = []
        for order, vid in enumerate(VIDEOS, 1):
            s = q[(vid, seg)]
            cands.append({"id": f"s{seg}_{vid}", "q": s["q"] if s and s["q"] is not None else 0.0,
                          "fact_fail": bool(s and s["fact_fail"]), "conditioned_on": None,
                          "generation_order": order})
        positions.append({"position": seg, "candidates": cands})
    edges = []
    for r in seams:
        e = r["summary"]["e"] if r["summary"] and r["summary"]["e"] is not None else 0.0
        edges.append({"from": f"s{r['from_seg']}_{r['a']}", "to": f"s{r['from_seg'] + 1}_{r['b']}", "e": e})
    pool = {"kind": "CONSTRUCTED_TEST_DATA_NOT_RESULT",
            "note": "WHOLE_CLIP_WINDOWS: pseudo segments cut from three whole clips (c1, c2 mini; paper standard). "
                    "Not split generation; used only to test the review->pool->select->splice pipeline.",
            "pool_id": "R02_lovehina_windows_3x3", "objective": {"lambda": 1.0},
            "positions": positions, "edges": edges}
    dump("pool_constructed.json", pool)
    loaded = selector.load_pool(pool)
    res = {"no_facts": selector.run(loaded, apply_fact_constraints=False),
           "with_facts": selector.run(loaded, apply_fact_constraints=True)}
    from probes.selection_replay import replay
    res["lazy_replay"] = replay(loaded, facts=False)
    dump("pool_selection.json", res)
    path = res["no_facts"]["strategies"]["dp"]["path"]
    clips = []
    for cid in path:
        seg, vid = int(cid[1]), cid.split("_", 1)[1]
        t0, t1 = an_all[vid]["windows"][seg]
        out = WORK / "windows" / f"{cid}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        media._run([media.FFMPEG, "-v", "error", "-y", "-ss", f"{t0:.4f}", "-i", str(VIDEOS[vid]), "-t", f"{t1 - t0:.4f}",
                    "-c:v", "libx264", "-crf", "14", "-c:a", "aac", "-b:a", "192k", str(out)])
        clips.append(out)
    spl = media.splice(clips, WORK / "R02_constructed_dp_path.mp4")
    dump("pool_splice.json", {"path": path, **spl})
    return res


STEPS = ["objective", "segments", "controls", "seams", "pairs", "embed", "pool"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", nargs="*", choices=STEPS)
    args = ap.parse_args()
    an_all = {vid: analyse(vid) for vid in VIDEOS}
    for vid, an in an_all.items():
        print(vid, "windows", {k: (round(a, 3), round(b, 3)) for k, (a, b) in an["windows"].items()},
              "keys", {s: key_times(an, s) for s in (1, 2, 3)})
    for step in args.only or STEPS:
        t0 = time.time()
        globals()[f"step_{step}"](an_all, args.dry_run)
        print(f"step {step} done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
