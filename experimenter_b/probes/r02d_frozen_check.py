"""R02d: validate the scoring setup proposed for freezing (facts v3, J2 prompt, P2 frames, 3 samples) on the
three Love Hina whole clips. Writes records/R02/frozen_check.json."""
import json
from collections import Counter
from m2a_b import judge
from probes import r02_review_calibration as R

def main():
    facts = json.loads((R.B / "plans/story_facts.json").read_text(encoding="utf-8"))
    story = [s for s in facts["stories"] if s["id"] == "lovehina"][0]
    jobs = []
    for vid in R.VIDEOS:
        an = R.analyse(vid)
        for seg in (1, 2, 3):
            frames = R.frames_for(vid, an, seg, "P2")
            for rep in ("a", "b", "c"):
                jobs.append((f"R02d/v3/J2/{rep}/{vid}/seg{seg}",
                             judge.segment_messages(f"lovehina-{vid}-seg{seg}", story["segments"][seg - 1], R.MANGA,
                                                    R.SEG_IMG[seg], frames, variant="J2"),
                             {"video": vid, "segment": seg, "rep": rep, "frame_times": [f["t"] for f in frames]}))
    recs = R.run_calls(jobs)
    rows, units = [], {}
    for (tag, _, meta), rec in zip(jobs, recs):
        seg = story["segments"][meta["segment"] - 1]
        s = judge.summarize_segment(rec.get("parsed", {}), [f["id"] for f in seg["required"]], meta["frame_times"])
        row = {"video": meta["video"], "segment": meta["segment"], "rep": meta["rep"], "key": rec["key"],
               "usage": rec.get("usage"), "elapsed_s": rec["elapsed_s"], "q": s["q"],
               "items": s["items"]["values"], "facts": {k: v["status"] for k, v in s["facts"].items()}}
        rows.append(row)
        units.setdefault((meta["video"], meta["segment"]), []).append(row)
    summary = []
    for (vid, seg), rs in units.items():
        fids = list(rs[0]["facts"])
        maj = {}
        for f in fids:
            c = Counter(r["facts"][f] for r in rs).most_common()
            maj[f] = c[0][0] if c[0][1] >= 2 else "UNKNOWN"
        qs = [r["q"] for r in rs if r["q"] is not None]
        summary.append({"video": vid, "segment": seg, "q_samples": qs, "q_mean": round(sum(qs) / len(qs), 4),
                        "q_range": round(max(qs) - min(qs), 4),
                        "facts_unanimous": sum(len({r["facts"][f] for r in rs}) == 1 for f in fids), "n_facts": len(fids),
                        "majority": maj})
        print(vid, seg, qs, maj)
    (R.OUT / "frozen_check.json").write_text(json.dumps({"rows": rows, "units": summary}, ensure_ascii=False, indent=1) + "\n",
                                             encoding="utf-8")

if __name__ == "__main__":
    main()
