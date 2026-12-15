"""Freeze a candidate-pool run plan for one story (split 3 x K, optionally whole x 2).

Run from the repository root after plans/prepare_segments.py:

    python3 experimenter_b/plans/make_pool_plan.py lovehina W02 --k 3
    python3 experimenter_b/plans/make_pool_plan.py kick W03 --k 3 --whole 2

Every job uses the same model and output spec as D01 (Seedance 2.0 mini, 720p,
16:9, audio on, reference mode, no seed).  Split jobs send one segment storyboard
image and the upstream template filled with that segment's clips; whole jobs send
the full storyboard and the full script (identical to D01's request form).

Candidates of one position share the identical request (same input hash), so
they are independent samples and can be re-ordered in offline replay.  The plan
records generation order; the executor runs wave c1 (all positions) first, then
c2, then c3, so the first wave checks inputs and decoding before more is spent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experimenter_b"))

from m2a_b import media, pricing, seedance_ark as A  # noqa: E402
from m2a_b.runner import build_payload  # noqa: E402

MODEL_KEY = "seedance-2.0-mini"
SEGIN = ROOT / "experimenter_b/plans/segment_inputs.json"
FACTS = ROOT / "experimenter_b/plans/story_facts.json"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("story")
    ap.add_argument("wave")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--whole", type=int, default=0, help="number of whole-clip candidates (0 for lovehina: D01 exists)")
    args = ap.parse_args(argv)

    seg_in = json.loads(SEGIN.read_text(encoding="utf-8"))
    entry = [s for s in seg_in["stories"] if s["story"] == args.story][0]
    common = {"model": pricing.model_id(MODEL_KEY), "mode": "reference", "resolution": "720p", "ratio": "16:9",
              "generate_audio": True, "watermark": False, "return_last_frame": False,
              "generation_setting": "SINGLE_OUTPUT", "evaluation_node": "EVAL-S", "conditioned_on": []}
    jobs = []
    for k in range(1, args.k + 1):
        for seg in entry["segments"]:
            jobs.append(dict(common, card="D05", group=f"split3__{MODEL_KEY}",
                             logical_job_id=f"{args.wave}/{args.story}/split/seg{seg['segment']}/c{k}",
                             position=seg["segment"], candidate=k, generation_order=k,
                             prompt_file=seg["prompt"], images=[seg["image"]["path"]], duration=seg["duration"],
                             source_panels=[f"{args.story} storyboard panels {seg['clips']}"]))
    for k in range(1, args.whole + 1):
        jobs.append(dict(common, card="D01", group=f"whole__{MODEL_KEY}",
                         logical_job_id=f"{args.wave}/{args.story}/whole/c{k}", position=0, candidate=k,
                         generation_order=k, prompt_file=entry["whole"]["prompt"], images=[entry["whole"]["image"]],
                         duration=15, source_panels=[f"{args.story} storyboard panels 1-6"]))
    for j in jobs:
        j["expected_input_hash"] = A.payload_hash(build_payload(j))
    est = [pricing.estimate_cost(MODEL_KEY, "720p", j["duration"])["cost_cny"] for j in jobs]
    plan = {
        "kind": "frozen_run_plan", "wave_id": args.wave, "story": args.story,
        "cards": sorted({j["card"] for j in jobs}),
        "wave_cap_cny": round(sum(est) + 0.1, 2),
        "wave_cap_note": f"{len(jobs)} jobs, {MODEL_KEY} 720p observed-billing estimate {round(sum(est), 4)} + 0.1",
        "ledger_dir": "experimenter_b/ledger", "output_dir": f"private_data/runs/{args.wave}",
        "records_dir": f"experimenter_b/records/runs/{args.wave}",
        "budget": {"currency": "CNY", "max_total_amount": 300,
                   "operations": {"video": {"max_amount": 200, "max_concurrent": 3}}},
        "facts_version": json.loads(FACTS.read_text(encoding="utf-8"))["version"],
        "segment_inputs_sha256": media.sha256(SEGIN),
        "deviations_from_D01": [
            "split jobs: one segment storyboard (its panels, original labels) instead of the full storyboard",
            "split jobs: script restricted to the segment's clips; characters and template unchanged",
            "split jobs: duration per segment from story_facts (sum 15 s)",
        ],
        "execution_protocol": [
            "wave 1: submit c1 of every position (concurrency <= 3); wait; download; media check; booked cost",
            "inspect wave 1 frames for input or decoding problems before spending more; stop if any",
            "wave 2: c2 of every position; wave 3: c3 of every position",
            "never resubmit a SUBMITTED/SUBMIT_UNCERTAIN job; reconcile first; failures are kept and booked",
            "a moderation-rejected task (not charged) may be resubmitted once under the same logical job",
        ],
        "jobs": jobs,
    }
    out = ROOT / f"experimenter_b/plans/{args.wave}_{args.story}_pool_sd20-mini.json"
    out.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(out.relative_to(ROOT), len(jobs), "jobs, estimate", round(sum(est), 4), "cap", plan["wave_cap_cny"])


if __name__ == "__main__":
    main()
