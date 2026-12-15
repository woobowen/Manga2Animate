"""Freeze the W01 / D01 plan for lovehina: inputs, parameters, hashes, caps.

D01 = upstream ref route on our channel: paper's storyboard.png as the single
reference_image, prompt = upstream video_generation_storyboard.txt + paper's
script.json, 720p, 16:9, 15 s, audio on, two candidates from the identical request
(no seed is sent, as upstream). Run from experimenter_b/:

    python plans/make_W01_D01.py [seedance-2.0-mini | seedance-2.0]

Default mini (decided 2026-12-11 with the user): our candidate/selection experiments
run on mini, so the whole-story baseline must use the same model; the paper's own
standard-model video stays as an external reference, it is not regenerated.
"""
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2a_b import seedance_ark as A, pricing  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "private_data/m2a_eval/lovehina"
TPL = ROOT / "upstream/Manga2Animate/prompts/video_generation_storyboard.txt"
SCRIPT = CASE / "ours_gemini/script.json"
SB = CASE / "ours_gemini/storyboard.png"
PROMPT = Path(__file__).resolve().parent / "inputs/lovehina_D01_ref_prompt.txt"

script = json.loads(SCRIPT.read_text(encoding="utf-8"))
PROMPT.parent.mkdir(parents=True, exist_ok=True)
PROMPT.write_text(TPL.read_text(encoding="utf-8").replace("<script>", json.dumps(script, ensure_ascii=False)),
                  encoding="utf-8")

MODEL_KEY = sys.argv[1] if len(sys.argv) > 1 else "seedance-2.0-mini"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rel = lambda p: str(Path(p).relative_to(ROOT))
job_common = {
    "card": "D01", "group": f"upstream_ref_route__{MODEL_KEY}", "model": pricing.model_id(MODEL_KEY),
    "mode": "reference", "prompt_file": rel(PROMPT), "images": [rel(SB)], "duration": 15, "resolution": "720p",
    "ratio": "16:9", "generate_audio": True, "watermark": False, "return_last_frame": False,
    "generation_setting": "SINGLE_OUTPUT", "evaluation_node": "EVAL-S", "conditioned_on": [],
    "source_panels": ["lovehina page, panels 1-6 (paper reading order)"],
}
jobs = [dict(job_common, logical_job_id=f"W01/D01/ref/c{k}", generation_order=k) for k in (1, 2)]
for j in jobs:
    from m2a_b.runner import build_payload
    j["expected_input_hash"] = A.payload_hash(build_payload(j))

plan = {
    "kind": "frozen_run_plan", "wave_id": "W01", "story": "lovehina", "cards": ["D01"],
    "wave_cap_cny": round(2 * pricing.estimate_cost(MODEL_KEY, "720p", 15)["cost_cny"] + 0.1, 2),
    "wave_cap_note": f"D01 only: 2 x 15 s {MODEL_KEY} 720p (observed-billing estimate) + 0.1 margin",
    "ledger_dir": "experimenter_b/ledger", "output_dir": "private_data/runs/W01",
    "records_dir": "experimenter_b/records/runs/W01",
    "budget": {"currency": "CNY", "max_total_amount": 300,
               "operations": {"video": {"max_amount": 200, "max_concurrent": 3}}},
    "comparison_contract_id": None,
    "deviations_from_upstream_B0": [
        *([f"video model changed to {pricing.model_id(MODEL_KEY)} (paper: Seedance 2.0 standard); report as 'upstream route on mini', not as the original B0"]
          if MODEL_KEY != "seedance-2.0" else []),
        "channel: Volcengine Ark (ark.cn-beijing.volces.com) with doubao-seedance-2-0-260128; paper: BytePlus with dreamina-seedance-2-0-260128",
        "image sent as base64 data URI; upstream uploads to ImgBB and sends the URL",
        "watermark=false and return_last_frame=false sent explicitly (upstream omits them; documented defaults are false)",
        "winner selection: upstream Gemini 3.1 Pro pairwise review is unavailable (no Gemini account yet); both raw candidates are kept and the choice is made by human review, recorded separately",
    ],
    "input_manifest": {
        "upstream_commit": "9f9d3d454c913f9e50eba9ba99b7d5b40e9c2999",
        "template": {"path": rel(TPL), "sha256": sha(TPL)},
        "script_json": {"path": rel(SCRIPT), "sha256": sha(SCRIPT), "source": "Manga2Animate eval data, lovehina/ours_gemini"},
        "storyboard_png": {"path": rel(SB), "sha256": sha(SB), "source": "Manga2Animate eval data, lovehina/ours_gemini"},
        "prompt": {"path": rel(PROMPT), "sha256": sha(PROMPT)},
        "paper_reference_video": {"path": rel(CASE / "ours_gemini/video_seedance2.mp4"),
                                  "sha256": sha(CASE / "ours_gemini/video_seedance2.mp4")},
    },
    "execution_protocol": [
        "submit c1 only; wait; check task id, download, media (1280x720, 24 fps, ~15 s, audio) and booked cost",
        "only if c1 is clean: submit c2; wait; same checks",
        "no automatic retries; a failed or uncertain submit is reconciled before any new attempt",
    ],
    "jobs": jobs,
}
out = Path(__file__).resolve().parent / f"W01_D01_lovehina_{MODEL_KEY.replace('seedance-2.0', 'sd20').strip('-') or 'sd20'}.json"
out.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(out, [j["expected_input_hash"][:12] for j in jobs])
