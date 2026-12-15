"""R02c: re-check lovehina segment 2 after rewording fact S2-F3 (J2 prompt, 3 samples per video)."""
import json
import sys
VER = sys.argv[1] if len(sys.argv) > 1 else "v2.1"
from m2a_b import judge
from probes import r02_review_calibration as R

def main():
    facts = json.loads((R.B / "plans/story_facts.json").read_text(encoding="utf-8"))
    seg = [s for s in facts["stories"] if s["id"] == "lovehina"][0]["segments"][1]
    jobs = []
    for vid in R.VIDEOS:
        an = R.analyse(vid)
        frames = R.frames_for(vid, an, 2, "P2")
        for rep in ("a", "b", "c"):
            jobs.append((f"R02c/{VER}/J2/{rep}/{vid}/seg2", judge.segment_messages(f"lovehina-{vid}-seg2", seg, R.MANGA, R.SEG_IMG[2],
                         frames, variant="J2"), {"video": vid, "rep": rep, "frame_times": [f["t"] for f in frames]}))
    recs = R.run_calls(jobs)
    rows = []
    for (tag, _, meta), rec in zip(jobs, recs):
        s = judge.summarize_segment(rec.get("parsed", {}), [f["id"] for f in seg["required"]], meta["frame_times"])
        rows.append({"video": meta["video"], "rep": meta["rep"], "key": rec["key"], "usage": rec.get("usage"),
                     "elapsed_s": rec["elapsed_s"], "q": s["q"], "facts": {k: v["status"] for k, v in s["facts"].items()}})
        print(meta["video"], meta["rep"], s["q"], rows[-1]["facts"])
    (R.OUT / f"fact_fix_S2F3_{VER}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
