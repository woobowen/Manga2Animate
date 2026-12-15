"""R05b: does a more specific reviewer prompt make candidates distinguishable? (dev pool only)

J3 (segment) and S2 (seam) add explicit defect checklists.  Each of the 9 candidates and 18 seams
gets 3 samples (t1-t3) under the new prompts; reliability is compared with the frozen prompts on
their first 3 samples (s1-s3), same frames, same sample count.  Writes records/R05/prompt_reliability.json.
"""
import json
import statistics as st
import sys

SAMPLES = sys.argv[1].split(",") if len(sys.argv) > 1 else ["t1", "t2", "t3"]

from m2a_b import judge
from probes import r04_score_pool as P


def icc(groups):
    w = st.mean(st.variance(g) for g in groups)
    n = st.mean(len(g) for g in groups)
    b = max(0.0, st.variance([st.mean(g) for g in groups]) - w / n)
    return {"within_sd": round(w ** 0.5, 4), "between_sd": round(b ** 0.5, 4), "icc_single": round(b / (b + w), 3) if b + w else None,
            "reliability_k3": round(b / (b + w / 3), 3) if b + w else None}


def main():
    cands = P.candidates()
    segs, seams = P.units(cands)
    jobs = []
    for u, v in segs.items():
        for s in SAMPLES:
            msgs = judge.segment_messages(f"lovehina-{u}", P.STORY["segments"][v["seg"] - 1], P.MANGA, P.SEG_IMG[v["seg"]],
                                          v["frames"], variant="J3")
            jobs.append({"messages": msgs, "tag": f"R05b/seg/{u}/P2/J3/{s}", "variant": "J3", "sample": s,
                         "meta": {"unit": u, "kind": "segment", "segment": v["seg"], "plan": "P2", "sample": s,
                                  "frame_times": [f["t"] for f in v["frames"]]}})
    for u, v in seams.items():
        for s in SAMPLES:
            sf = v["from_seg"]
            msgs = judge.seam_messages(f"lovehina-{u}", P.STORY["seams"][sf - 1], P.MANGA, [P.SEG_IMG[sf], P.SEG_IMG[sf + 1]],
                                       v["tail"], v["head"], variant="S2")
            jobs.append({"messages": msgs, "tag": f"R05b/seam/{u}/S2/{s}", "variant": "S2", "sample": s,
                         "meta": {"unit": u, "kind": "seam", "from_seg": sf, "sample": s,
                                  "frame_times": [f["t"] for f in v["tail"]] + [f["t"] for f in v["head"]]}})
    print("calls", len(jobs), flush=True)
    rows = [P.summarize(j, r) for j, r in zip(jobs, P.run_jobs(jobs))]
    prev_path = P.OUT.parent / "R05/prompt_reliability.json"
    if prev_path.exists():
        prev = json.loads(prev_path.read_text(encoding="utf-8")).get("rows", [])
        keys = {r["key"] for r in rows}
        rows = [r for r in prev if r["key"] not in keys] + rows
    old = json.loads((P.OUT / "unit_samples.json").read_text(encoding="utf-8"))["rows"]
    def groups(rs, kind, ids):
        g = {}
        for r in rs:
            if r["kind"] == kind and r["sample"] in ids and r["summary"] and not r["unit"].startswith("D01") and r["plan"] in ("P2", "seam"):
                v = r["summary"]["q"] if kind == "segment" else r["summary"]["e"]
                if v is not None:
                    g.setdefault(r["unit"], []).append(v)
        return g
    res = {}
    for kind in ("segment", "seam"):
        g_old = groups(old, kind, {"s1", "s2", "s3"})
        g_new = groups(rows, kind, {"t1", "t2", "t3"})
        g_old5 = groups(old, kind, {"s1", "s2", "s3", "s4", "s5"})
        g_new5 = groups(rows, kind, {"t1", "t2", "t3", "t4", "t5"})
        res[kind] = {"frozen": icc(list(g_old.values())), "new": icc(list(g_new.values())),
                     "frozen_5": icc(list(g_old5.values())), "new_5": icc(list(g_new5.values())),
                     "means_frozen": {u: round(st.mean(v), 3) for u, v in sorted(g_old.items())},
                     "means_new": {u: round(st.mean(v), 3) for u, v in sorted(g_new.items())}}
    integ = {}
    for r in rows:
        if r["kind"] == "segment" and r["summary"]:
            integ.setdefault(r["unit"], []).append(r["summary"]["items"]["values"].get("画面完整性"))
    res["integrity_J3"] = integ
    res["rows"] = rows
    (P.OUT.parent / "R05").mkdir(exist_ok=True)
    (P.OUT.parent / "R05/prompt_reliability.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("segment", "seam")}, ensure_ascii=False, indent=1))
    print("integrity J3", integ)


if __name__ == "__main__":
    main()
