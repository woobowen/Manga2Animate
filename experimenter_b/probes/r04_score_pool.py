"""R04: score the real Love Hina 3x3 pool and the D01 whole clips with the frozen reviewer.

Run from experimenter_b/ with ECNU_API_KEY set:
    python3 -m probes.r04_score_pool [--samples 5] [--dispute 3 4] [--steps base dispute escalate whole sheets]

Frozen setup (phase-1 report §5): facts v3, J2 segment prompt, P2 frames, seam prompt
J1-seam with 0.75 s tail/head at 8 fps.  The main experiment uses samples s1-s3; this
development pool collects s1-s5 for every unit, s6-s10 for the most disputed units
(vote-count study), and escalates units whose required facts stay UNRESOLVED with
denser frames (P3) before marking them 待核.

Outputs: records/R04/unit_samples.json (every sample), records/R04/pool_main.json
(REAL_POOL, 3 samples), media sheets under media/W02/.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from m2a_b import judge, media

B = Path(__file__).resolve().parents[1]
ROOT = B.parent
OUT = B / "records/R04"
WORK = ROOT / "private_data/review/R04"
MEDIA = B / "media/W02"
FACTS = json.loads((B / "plans/story_facts.json").read_text(encoding="utf-8"))
FACTS_VERSION = str(FACTS["version"])
STORY = [s for s in FACTS["stories"] if s["id"] == "lovehina"][0]
MANGA = [ROOT / "private_data/m2a_eval/lovehina/manga/lovehina_manga.jpg"]
SEGIN = json.loads((B / "plans/segment_inputs.json").read_text(encoding="utf-8"))
SEG_IMG = {s["segment"]: ROOT / s["image"]["path"] for s in SEGIN["stories"][0]["segments"]}
JUDGE = judge.Judge(cache_dir=B / "records/judge_cache", call_log=B / "records/review_calls.jsonl")
PLAN_P3 = media.SamplePlan("P3_4fps_dense12", base_fps=4.0, first_last=True, dense_fps=12.0, key_pad=0.5)
WHOLE = {"D01c1": B / "media/W01/W01_D01_ref_c1__a2.mp4", "D01c2": B / "media/W01/W01_D01_ref_c2__a1.mp4"}


def dump(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- candidates

def candidates():
    """Split candidates from W02 run records: {id: {seg, k, file, sha256, task}}."""
    out = {}
    for f in sorted((B / "records/runs/W02").glob("*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec.get("execution_status") != "SUCCEEDED":
            continue
        parts = rec["logical_job_id"].split("/")          # W02/lovehina/split/seg1/c1
        seg, k = int(parts[3][3:]), int(parts[4][1:])
        out[f"s{seg}c{k}"] = {"seg": seg, "k": k, "file": ROOT / rec["outputs"][0], "sha256": rec["output_hashes"][0],
                              "task": rec["provider_job_id"], "attempt": rec["attempt_id"]}
    return out


def analyse(path, window=None):
    info = media.probe(path)
    prof = media.motion_profile(path)
    cuts = media.detect_cuts(prof, info["fps"])
    t0, t1 = window or (0.0, info["n_frames"] / info["fps"])
    inner = [c["t"] for c in cuts if t0 + 0.1 < c["t"] < t1 - 0.1]
    cut_frames = {c["frame"] for c in cuts}
    peaks = []
    for dval, idx in sorted(((d, k) for k, d in enumerate(prof["d"])), reverse=True):
        t = (idx + 1) / info["fps"]          # transition idx -> idx+1
        if t0 + 0.1 <= t <= t1 - 0.1 and all(abs(idx + 1 - cf) > 2 for cf in cut_frames) \
                and all(abs(t - x) >= 0.5 for x in inner + peaks):
            peaks.append(round(t, 4))
        if len(peaks) >= 2:
            break
    return {"info": info, "cuts": cuts, "keys": sorted(inner + peaks), "window": (t0, t1)}


def unit_frames(uid, path, an, plan):
    picks = media.plan_indices(an["info"]["n_frames"], an["info"]["fps"], plan,
                               key_times=an["keys"] if plan.dense_fps else (), window=an["window"])
    return media.extract_frames(path, picks, WORK / "frames" / uid / plan.name)


def seam_side(uid, path, an, side):
    plan = media.PLAN_SEAM_TAIL if side == "tail" else media.PLAN_SEAM_HEAD
    picks = media.plan_indices(an["info"]["n_frames"], an["info"]["fps"], plan, window=an["window"])
    return media.extract_frames(path, picks, WORK / "frames" / uid / plan.name)


# ---------------------------------------------------------------- calls

def run_jobs(jobs, workers=3):
    """jobs: dicts with messages, tag, variant, sample, meta -> records in order."""
    def one(j):
        return JUDGE.ask(j["messages"], j["tag"], j["meta"], prompt_variant=j["variant"], sample_id=j["sample"],
                         facts_version=FACTS_VERSION)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, jobs))


def seg_job(uid, seg, frames, sample, plan_name, step):
    msgs = judge.segment_messages(f"lovehina-{uid}", STORY["segments"][seg - 1], MANGA, SEG_IMG[seg], frames, variant="J2")
    return {"messages": msgs, "tag": f"R04/{step}/seg/{uid}/{plan_name}/J2/{sample}", "variant": "J2", "sample": sample,
            "meta": {"unit": uid, "kind": "segment", "segment": seg, "plan": plan_name, "sample": sample,
                     "frame_times": [f["t"] for f in frames]}}


def seam_job(sid, s_from, tail, head, sample, step):
    seam = STORY["seams"][s_from - 1]
    msgs = judge.seam_messages(f"lovehina-{sid}", seam, MANGA, [SEG_IMG[s_from], SEG_IMG[s_from + 1]], tail, head)
    return {"messages": msgs, "tag": f"R04/{step}/seam/{sid}/J1-seam/{sample}", "variant": "J1-seam", "sample": sample,
            "meta": {"unit": sid, "kind": "seam", "from_seg": s_from, "sample": sample,
                     "frame_times": [f["t"] for f in tail] + [f["t"] for f in head]}}


def summarize(job, rec):
    m = job["meta"]
    if m["kind"] == "segment":
        req = [f["id"] for f in STORY["segments"][m["segment"] - 1]["required"]]
        s = judge.summarize_segment(rec.get("parsed", {}), req, m["frame_times"]) if "parsed" in rec else None
    else:
        s = judge.summarize_seam(rec.get("parsed", {}), m["frame_times"]) if "parsed" in rec else None
    return {"unit": m["unit"], "kind": m["kind"], "plan": m.get("plan", "seam"), "sample": m["sample"], "key": rec["key"],
            "tag": job["tag"], "cached": rec["cached"], "elapsed_s": rec["elapsed_s"], "usage": rec.get("usage"),
            "returned_model": rec.get("returned_model"), "parse_error": rec.get("error"), "summary": s}


# ---------------------------------------------------------------- steps

def units(cands):
    """Segment units and seam units of the split pool, with their frames."""
    segs, seams, an = {}, {}, {}
    for cid, c in cands.items():
        an[cid] = analyse(c["file"])
        segs[cid] = {"seg": c["seg"], "frames": unit_frames(cid, c["file"], an[cid], media.PLAN_2FPS_DENSE),
                     "path": c["file"], "an": an[cid]}
    for a, ca in cands.items():
        for b, cb in cands.items():
            if cb["seg"] == ca["seg"] + 1:
                seams[f"{a}->{b}"] = {"from_seg": ca["seg"], "tail": seam_side(a, ca["file"], an[a], "tail"),
                                      "head": seam_side(b, cb["file"], an[b], "head")}
    return segs, seams


def step_base(cands, n_samples, step="base"):
    segs, seams = units(cands)
    samples = [f"s{i}" for i in range(1, n_samples + 1)]
    jobs = [seg_job(u, v["seg"], v["frames"], s, "P2", step) for u, v in segs.items() for s in samples]
    jobs += [seam_job(u, v["from_seg"], v["tail"], v["head"], s, step) for u, v in seams.items() for s in samples]
    print(f"{step}: {len(jobs)} calls", flush=True)
    recs = run_jobs(jobs)
    return [summarize(j, r) for j, r in zip(jobs, recs)], segs, seams


def dispute_scores(rows):
    """Per unit: SD of q/e over samples + 0.5 per required fact whose votes are not unanimous."""
    by = {}
    for r in rows:
        if r["plan"] in ("P2", "seam") and r["summary"]:
            by.setdefault((r["kind"], r["unit"]), []).append(r["summary"])
    score = {}
    for (kind, u), ss in by.items():
        vals = [s["q"] if kind == "segment" else s["e"] for s in ss]
        vals = [v for v in vals if v is not None]
        sd = st.pstdev(vals) if len(vals) > 1 else 0.0
        split = 0
        if kind == "segment":
            for fid in ss[0]["facts"]:
                split += len({s["facts"][fid]["status"] for s in ss}) > 1
        score[(kind, u)] = round(sd + 0.5 * split, 4)
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--dispute", type=int, nargs=2, default=[3, 4], metavar=("N_SEGMENTS", "N_SEAMS"))
    ap.add_argument("--steps", nargs="*", default=["base", "dispute", "escalate", "whole"])
    args = ap.parse_args()
    cands = candidates()
    print("candidates:", sorted(cands), flush=True)
    t0 = time.time()
    rows = []
    if "base" in args.steps:
        base, segs, seams = step_base(cands, args.samples)
        rows += base
    if "dispute" in args.steps:
        score = dispute_scores(rows)
        top_seg = [u for (k, u), _ in sorted(score.items(), key=lambda x: -x[1]) if k == "segment"][: args.dispute[0]]
        top_seam = [u for (k, u), _ in sorted(score.items(), key=lambda x: -x[1]) if k == "seam"][: args.dispute[1]]
        jobs = [seg_job(u, segs[u]["seg"], segs[u]["frames"], f"s{i}", "P2", "dispute") for u in top_seg for i in range(6, 11)]
        jobs += [seam_job(u, seams[u]["from_seg"], seams[u]["tail"], seams[u]["head"], f"s{i}", "dispute")
                 for u in top_seam for i in range(6, 11)]
        print("dispute units:", top_seg, top_seam, len(jobs), "calls", flush=True)
        rows += [summarize(j, r) for j, r in zip(jobs, run_jobs(jobs))]
        dump("dispute_selection.json", {"scores": {f"{k}:{u}": v for (k, u), v in score.items()},
                                        "segments": top_seg, "seams": top_seam,
                                        "rule": "SD of q/e over s1-s5 + 0.5 per required fact with split votes"})
    if "escalate" in args.steps:
        # required facts UNRESOLVED on the main 3 samples -> P3 frames, 2 more J2 samples
        main3 = {}
        for r in rows:
            if r["kind"] == "segment" and r["plan"] == "P2" and r["sample"] in ("s1", "s2", "s3"):
                main3.setdefault(r["unit"], []).append(r["summary"])
        todo = []
        for u, ss in main3.items():
            req = [f["id"] for f in STORY["segments"][segs[u]["seg"] - 1]["required"]]
            if judge.aggregate_segment(ss, req)["pending"]:
                todo.append(u)
        jobs = []
        for u in todo:
            fr = unit_frames(u, segs[u]["path"], segs[u]["an"], PLAN_P3)
            jobs += [seg_job(u, segs[u]["seg"], fr, f"e{i}", PLAN_P3.name, "escalate") for i in (1, 2)]
        print("escalate units:", todo, len(jobs), "calls", flush=True)
        rows += [summarize(j, r) for j, r in zip(jobs, run_jobs(jobs))]
    if "whole" in args.steps:
        # D01 whole clips: the same three story windows (cut after panels 2 and 4), same reviewer
        jobs = []
        for vid, path in WHOLE.items():
            info = media.probe(path)
            cuts = media.detect_cuts(media.motion_profile(path), info["fps"])
            b = [0.0, cuts[1]["t"], cuts[3]["t"], info["n_frames"] / info["fps"]]
            ans = {s: analyse(path, (b[s - 1], b[s])) for s in (1, 2, 3)}
            for s in (1, 2, 3):
                fr = unit_frames(f"{vid}w{s}", path, ans[s], media.PLAN_2FPS_DENSE)
                jobs += [seg_job(f"{vid}w{s}", s, fr, f"s{i}", "P2", "whole") for i in range(1, args.samples + 1)]
            for s in (1, 2):
                tail = seam_side(f"{vid}w{s}", path, ans[s], "tail")
                head = seam_side(f"{vid}w{s + 1}", path, ans[s + 1], "head")
                jobs += [seam_job(f"{vid}w{s}->{vid}w{s + 1}", s, tail, head, f"s{i}", "whole")
                         for i in range(1, args.samples + 1)]
        print("whole-clip units:", len(jobs), "calls", flush=True)
        rows += [summarize(j, r) for j, r in zip(jobs, run_jobs(jobs))]
    old = []
    if (OUT / "unit_samples.json").exists():
        old = json.loads((OUT / "unit_samples.json").read_text(encoding="utf-8"))["rows"]
    keys = {r["key"] for r in rows}
    rows = [r for r in old if r["key"] not in keys] + rows
    dump("unit_samples.json", {"facts_version": FACTS_VERSION, "candidates": {k: {**v, "file": str(v["file"])} for k, v in cands.items()},
                               "rows": rows})
    print(f"done in {time.time() - t0:.0f}s; real calls {sum(not r['cached'] for r in rows)}", flush=True)


if __name__ == "__main__":
    main()
