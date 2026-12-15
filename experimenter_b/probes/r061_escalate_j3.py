"""R06.1: run the pre-registered escalation for the J3 reviewer (free school API, no video cost).

Protocol (execution plan §8, unchanged): a required fact without a strict majority on the
selection samples -> denser frames P3 (4 fps + 12 fps around key times) and 2 more samples
(e1, e2) with the *same* prompt (J3).  Still unresolved -> 待核.  Escalation votes are only
used for the unresolved facts; q never comes from them.  Held-out samples are never used.

Which units: those pending under either fixed split (A: t1-t3, B: t3-t5).
Run from experimenter_b/ with ECNU_API_KEY set:  python3 -m probes.r061_escalate_j3
Writes records/R061/j3_escalation.json (rows in the same format as unit_samples.json).
"""

from __future__ import annotations

import json
from pathlib import Path

from m2a_b import judge, scoring
from probes import r04_score_pool as P

B = Path(__file__).resolve().parents[1]
OUT = B / "records/R061"
SPLITS = {"A": ["t1", "t2", "t3"], "B": ["t3", "t4", "t5"]}


def pending_units():
    rows = json.loads((B / "records/R05/prompt_reliability.json").read_text(encoding="utf-8"))["rows"]
    units = scoring.units_from_rows(rows)
    todo = {}
    for name, ids in SPLITS.items():
        for uid, u in units.items():
            if u.kind != "node":
                continue
            req = [f["id"] for f in P.STORY["segments"][int(uid[1]) - 1]["required"]]
            v = scoring.verdict(u, ids, req, use_escalation=False)
            if v.pending:
                todo.setdefault(uid, []).append(name)
    return todo


def main():
    todo = pending_units()
    print("pending under J3:", todo, flush=True)
    cands = P.candidates()
    segs, _ = P.units(cands)
    jobs = []
    for u in sorted(todo):
        fr = P.unit_frames(u, segs[u]["path"], segs[u]["an"], P.PLAN_P3)
        for i in (1, 2):
            msgs = judge.segment_messages(f"lovehina-{u}", P.STORY["segments"][segs[u]["seg"] - 1], P.MANGA,
                                          P.SEG_IMG[segs[u]["seg"]], fr, variant="J3")
            jobs.append({"messages": msgs, "tag": f"R061/escalate/seg/{u}/{P.PLAN_P3.name}/J3/e{i}", "variant": "J3",
                         "sample": f"e{i}", "meta": {"unit": u, "kind": "segment", "segment": segs[u]["seg"],
                                                     "plan": P.PLAN_P3.name, "sample": f"e{i}",
                                                     "frame_times": [f["t"] for f in fr]}})
    print("calls", len(jobs), flush=True)
    rows = [P.summarize(j, r) for j, r in zip(jobs, P.run_jobs(jobs))]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "j3_escalation.json").write_text(json.dumps({"facts_version": P.FACTS_VERSION, "prompt": "J3", "plan": P.PLAN_P3.name,
                                                        "pending_before": todo, "rows": rows},
                                                       ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for r in rows:
        print(r["unit"], r["sample"], {k: v["status"] for k, v in (r["summary"] or {}).get("facts", {}).items()})


if __name__ == "__main__":
    main()
