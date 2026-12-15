"""Build the six W01 Seedance requests for one case offline and record what goes in.

No network. Writes request descriptions (no base64), prompt texts, input hashes and
cost estimates. usage: python probes/w01_dryrun.py <case_dir> <out_dir>
"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2a_b import seedance_ark as A, pricing  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TPL = (ROOT / "upstream/Manga2Animate/prompts/video_generation_storyboard.txt").read_text(encoding="utf-8")
case, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
script = json.loads((case / "ours_gemini/script.json").read_text(encoding="utf-8"))
MODEL = pricing.model_id("seedance-2.0")


def unit_script(clip_ids):
    clips = [c for c in script["clips"] if c["id"] in clip_ids]
    used = {int(x) for c in clips for x in re.findall(r"Character\[(\d+)\]", c["description"])}
    return {"characters": [c for c in script["characters"] if c["id"] in used], "clips": clips}


jobs = [
    # D01 / B0: upstream ref route, whole storyboard + whole script, 15 s, two candidates
    *[{"logical_job_id": f"W01/D01/ref/c{k}", "card": "D01", "setting": "B0 (channel: Volcengine)",
       "script": script, "image": case / "ours_gemini/storyboard.png", "duration": 15} for k in (1, 2)],
    # D05 / B1: two units, storyboard row (padded to a legal aspect) + that unit's clips
    *[{"logical_job_id": f"W01/D05/u1/c{k}", "card": "D05", "setting": "B1 split unit 1 (clips 1-3)",
       "script": unit_script({1, 2, 3}), "image": case / "w01_inputs/storyboard_row1_panels1-3_pad.png",
       "duration": 8} for k in (1, 2)],
    *[{"logical_job_id": f"W01/D05/u2/c{k}", "card": "D05", "setting": "B1 split unit 2 (clips 4-6)",
       "script": unit_script({4, 5, 6}), "image": case / "w01_inputs/storyboard_row2_panels4-6_pad.png",
       "duration": 7} for k in (1, 2)],
]
records, total = [], 0.0
for j in jobs:
    prompt = TPL.replace("<script>", json.dumps(j["script"], ensure_ascii=False))
    payload = A.build_create_payload(model=MODEL, prompt=prompt, mode="reference", images=[j["image"]],
                                     duration=j["duration"], resolution="720p", ratio="16:9",
                                     generate_audio=True, watermark=False)
    est = A.estimate(payload)
    total += est["cost_cny"]
    pfile = out / (j["logical_job_id"].replace("/", "_") + "_prompt.txt")
    pfile.write_text(prompt, encoding="utf-8")
    records.append({"logical_job_id": j["logical_job_id"], "card": j["card"], "setting": j["setting"],
                    "image_file": str(Path(j["image"]).relative_to(ROOT)), "prompt_file": pfile.name,
                    "request": A.describe(payload), "estimate_cny": est["cost_cny"]})
same = {r["logical_job_id"]: r["request"]["input_hash"] for r in records}
summary = {"kind": "OFFLINE_DRY_RUN_NOT_SUBMITTED", "case": case.name, "model": MODEL,
           "video_tasks": len(records), "output_seconds": sum(j["duration"] for j in jobs),
           "estimated_total_cny": round(total, 2),
           "note": "candidates c1/c2 share one request (identical input_hash): Seedance has no seed, they differ only by sampling",
           "jobs": records}
(out / "W01_dryrun_requests.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: summary[k] for k in ("video_tasks", "output_seconds", "estimated_total_cny")}))
for r in records:
    t = r["request"]["content"][0]
    print(r["logical_job_id"], r["request"]["duration"], "s |", t["chars"], "chars", t["warnings"] or "", "|",
          r["request"]["content"][1]["role"], "|", r["request"]["input_hash"][:12], "|", r["estimate_cny"])
