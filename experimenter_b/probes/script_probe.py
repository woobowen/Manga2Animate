"""Probe: can ecnu-max write an upstream-format animation script from manga panels?

Mirrors upstream `src/create_script.py` round 0 ("without" mode): six panel images
first, then the `create_script_without_feedback.txt` prompt with the character
description and transcript filled in. Differences from upstream, recorded in the
output: model (ecnu-max instead of Gemini, no thinking_level setting), panels
cropped by hand instead of MAGI, transcript typed by hand instead of MAGI OCR.

usage: python probes/script_probe.py <case_dir> <transcript.txt> <out_dir> [n]
case_dir must contain panels/panel1..6.png and ours_gemini/character_description.json
"""

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2a_b import ecnu_llm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "upstream/Manga2Animate/prompts/create_script_without_feedback.txt"


def main():
    case, transcript, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    out.mkdir(parents=True, exist_ok=True)
    prompt = TEMPLATE.read_text(encoding="utf-8")
    prompt = prompt.replace("{Target Character Description}",
                            (case / "ours_gemini/character_description.json").read_text(encoding="utf-8"))
    prompt = prompt.replace("{Target Transcript}", transcript.read_text(encoding="utf-8"))
    parts = [ecnu_llm.image_part(case / f"panels/panel{i}.png") for i in range(1, 7)]
    parts.append({"type": "text", "text": prompt})
    for i in range(1, n + 1):
        t0 = time.time()
        resp = ecnu_llm.chat([{"role": "user", "content": parts}], model="ecnu-max")
        raw = ecnu_llm.text_of(resp)
        (out / f"script_{i}_raw.txt").write_text(raw, encoding="utf-8")
        meta = {"model_requested": "ecnu-max", "model_reported": resp.get("model"),
                "usage": resp.get("usage"), "elapsed_s": round(time.time() - t0, 1),
                "deviations_from_upstream": ["text model ecnu-max (upstream: Gemini, thinking HIGH)",
                                             "panels cropped by hand (upstream: MAGI)",
                                             "transcript typed by hand, speakers unknown (upstream: MAGI OCR)"]}
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        try:
            script = json.loads(m.group()) if m else None
            meta["json_valid"] = script is not None
        except json.JSONDecodeError as e:
            script, meta["json_valid"], meta["json_error"] = None, False, str(e)
        if script is not None:
            (out / f"script_{i}.json").write_text(json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8")
            meta["n_clips"] = len(script.get("clips", []))
        (out / f"script_{i}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
