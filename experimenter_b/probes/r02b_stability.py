"""R02b: how stable is the reviewer, and does a stricter FAIL rule (J2) help? (no video cost)

Run from experimenter_b/ after r02_review_calibration:  python3 -m probes.r02b_stability

- J1 repeats: every P2 segment unit gets two more identical calls (tags repeat2/3),
  so each unit has >= 3 samples; 6 seam pairs get two more calls each.
- J2: the same 9 P2 units twice with the strict FAIL/UNKNOWN rules, and the three
  "key windows removed" controls once, to see whether false FAILs turn into UNKNOWN.
Writes records/R02/stability.json.
"""

from __future__ import annotations

import json
from collections import Counter

from m2a_b import judge
from probes import r02_review_calibration as R

SEAM_PAIRS = [(1, "c1", "c1"), (1, "c2", "c2"), (1, "paper", "paper"), (2, "c1", "c2"), (2, "c2", "c1"), (2, "paper", "c1")]


def main():
    an_all = {vid: R.analyse(vid) for vid in R.VIDEOS}
    jobs = []
    for vid, an in an_all.items():
        for seg in (1, 2, 3):
            segment = R.STORY["segments"][seg - 1]
            frames = R.frames_for(vid, an, seg, "P2")
            uid = f"lovehina-{vid}-seg{seg}"
            meta = {"kind": "segment", "video": vid, "segment": seg, "frame_times": [f["t"] for f in frames]}
            for rep in ("repeat2", "repeat3"):
                jobs.append((f"R02b/J1/{rep}/{vid}/seg{seg}",
                             judge.segment_messages(uid, segment, R.MANGA, R.SEG_IMG[seg], frames), {**meta, "variant": "J1", "rep": rep}))
            for rep in ("j2a", "j2b"):
                jobs.append((f"R02b/J2/{rep}/{vid}/seg{seg}",
                             judge.segment_messages(uid, segment, R.MANGA, R.SEG_IMG[seg], frames, variant="J2"),
                             {**meta, "variant": "J2", "rep": rep}))
            if vid == "c1":
                keys = R.key_times(an, seg)
                dropped = [f for f in frames if all(abs(f["t"] - k) > 0.5 for k in keys)]
                jobs.append((f"R02b/J2/drop_key/seg{seg}",
                             judge.segment_messages(uid, segment, R.MANGA, R.SEG_IMG[seg], dropped, variant="J2"),
                             {"kind": "segment", "video": vid, "segment": seg, "variant": "J2", "rep": "drop_key",
                              "frame_times": [f["t"] for f in dropped]}))
    for s_from, va, vb in SEAM_PAIRS:
        seam = R.STORY["seams"][s_from - 1]
        tail = R.seam_frames(va, an_all[va], s_from, "tail")
        head = R.seam_frames(vb, an_all[vb], s_from + 1, "head")
        msgs = judge.seam_messages(f"lovehina-seam{s_from}{s_from + 1}-{va}-{vb}", seam, R.MANGA,
                                   [R.SEG_IMG[s_from], R.SEG_IMG[s_from + 1]], tail, head)
        for rep in ("repeat2", "repeat3"):
            jobs.append((f"R02b/J1/{rep}/seam{s_from}{s_from + 1}/{va}->{vb}", msgs,
                         {"kind": "seam", "from_seg": s_from, "a": va, "b": vb, "variant": "J1", "rep": rep,
                          "frame_times": [f["t"] for f in tail] + [f["t"] for f in head]}))
    print("calls:", len(jobs))
    recs = R.run_calls(jobs)
    rows = []
    for (tag, _, meta), rec in zip(jobs, recs):
        if meta["kind"] == "segment":
            seg = R.STORY["segments"][meta["segment"] - 1]
            summ = judge.summarize_segment(rec.get("parsed", {}), [f["id"] for f in seg["required"]], meta["frame_times"]) \
                if "parsed" in rec else None
        else:
            summ = judge.summarize_seam(rec.get("parsed", {}), meta["frame_times"]) if "parsed" in rec else None
        rows.append({**{k: v for k, v in meta.items() if k != "frame_times"}, "tag": tag, "key": rec["key"],
                     "elapsed_s": rec["elapsed_s"], "usage": rec.get("usage"), "parse_error": rec.get("error"),
                     "summary": summ})

    # ---- agreement analysis (J1: original P2 + repeats [+ repeat1 for c1]; J2: two samples)
    segs = {(r["video"], r["segment"]): r for r in json.loads((R.OUT / "segments.json").read_text()) if r["plan"] == "P2"}
    ctrl = [r for r in json.loads((R.OUT / "controls.json").read_text()) if r["control"] == "repeat"]
    units = []
    for vid in R.VIDEOS:
        for seg in (1, 2, 3):
            j1 = [segs[(vid, seg)]["summary"]] + [c["summary"] for c in ctrl if vid == "c1" and c["segment"] == seg] + \
                 [r["summary"] for r in rows if r["kind"] == "segment" and r["video"] == vid and r["segment"] == seg
                  and r["variant"] == "J1"]
            j2 = [r["summary"] for r in rows if r["kind"] == "segment" and r["video"] == vid and r["segment"] == seg
                  and r["variant"] == "J2" and r["rep"] != "drop_key"]
            facts = list(j1[0]["facts"])
            entry = {"video": vid, "segment": seg, "n_j1": len(j1), "n_j2": len(j2),
                     "q_j1": [s["q"] for s in j1], "q_j2": [s["q"] for s in j2], "facts": {}}
            for fid in facts:
                v1 = [s["facts"][fid]["status"] for s in j1]
                v2 = [s["facts"][fid]["status"] for s in j2]
                entry["facts"][fid] = {"J1": v1, "J2": v2, "J1_unanimous": len(set(v1)) == 1,
                                       "J1_majority": Counter(v1).most_common(1)[0][0]}
            units.append(entry)
    seams_all = {}
    base = json.loads((R.OUT / "seams.json").read_text())
    for s_from, va, vb in SEAM_PAIRS:
        e0 = [b["summary"]["e"] for b in base if b["from_seg"] == s_from and b["a"] == va and b["b"] == vb]
        es = [r["summary"]["e"] for r in rows if r["kind"] == "seam" and r["from_seg"] == s_from and r["a"] == va and r["b"] == vb]
        seams_all[f"{s_from}{s_from + 1}:{va}->{vb}"] = e0 + es
    fact_votes = [u["facts"][f] for u in units for f in u["facts"]]
    out = {"rows": rows, "units": units, "seams": seams_all,
           "summary": {"facts": len(fact_votes), "J1_unanimous": sum(v["J1_unanimous"] for v in fact_votes),
                       "J1_samples_per_fact": sorted({len(v["J1"]) for v in fact_votes}),
                       "q_range_j1": [round(max(u["q_j1"]) - min(u["q_j1"]), 3) for u in units],
                       "seam_e_range": {k: round(max(v) - min(v), 3) for k, v in seams_all.items()},
                       "J2_drop_key": [(r["segment"], {k.split('-')[-1]: v["status"] for k, v in r["summary"]["facts"].items()})
                                       for r in rows if r.get("rep") == "drop_key"]}}
    (R.OUT / "stability.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
