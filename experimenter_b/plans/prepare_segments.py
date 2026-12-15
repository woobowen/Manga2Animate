"""R01: build per-segment storyboards and prompts for the three stories (no network, no cost).

Run from the repository root:  python3 experimenter_b/plans/prepare_segments.py

For each story in plans/story_facts.json:
- detect the six storyboard panels (white-gutter method) and save the boxes;
- compose one storyboard image per segment from its panels, keeping the original
  "Panel k" labels, into private_data/inputs/<story>/ (git-ignored: derived from
  copyrighted manga);
- write the segment prompts (upstream template + that segment's clips, characters
  unchanged) and the whole-clip prompt to experimenter_b/plans/inputs/;
- write experimenter_b/plans/segment_inputs.json with every path, size, aspect
  ratio, hash, duration and dialogue word count;
- write a preview sheet per story (storyboard + segment images) for the report.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experimenter_b"))

from m2a_b import media, storyboard as sb  # noqa: E402
from m2a_b.seedance_ark import check_image_dims  # noqa: E402

FACTS = ROOT / "experimenter_b/plans/story_facts.json"
TEMPLATE = ROOT / "upstream/Manga2Animate/prompts/video_generation_storyboard.txt"
EVAL = ROOT / "private_data/m2a_eval"
INPUTS = ROOT / "private_data/inputs"
PROMPTS = ROOT / "experimenter_b/plans/inputs"
PREVIEW = ROOT / "experimenter_b/records/R01/assets"
OUT = ROOT / "experimenter_b/plans/segment_inputs.json"


def rel(p) -> str:
    return str(Path(p).resolve().relative_to(ROOT))


def main():
    facts = json.loads(FACTS.read_text(encoding="utf-8"))
    template = TEMPLATE.read_text(encoding="utf-8")
    manifest = {"kind": "segment_inputs", "facts_version": facts["version"],
                "template": {"path": rel(TEMPLATE), "sha256": media.sha256(TEMPLATE)},
                "method": "white-gutter panel detection; panels side by side with original labels; "
                          "prompt = upstream template with the script restricted to the segment's clips",
                "stories": []}
    for story in facts["stories"]:
        sid = story["id"]
        board = EVAL / sid / "ours_gemini/storyboard.png"
        script_path = EVAL / sid / "ours_gemini/script.json"
        script = json.loads(script_path.read_text(encoding="utf-8"))
        boxes = sb.detect_panels(board)
        if len(boxes) != len(script["clips"]):
            raise SystemExit(f"{sid}: {len(boxes)} panels detected, script has {len(script['clips'])} clips")
        panel_files = []
        for k, box in enumerate(boxes, 1):
            panel_files.append(sb.crop(board, box, INPUTS / sid / f"panel{k}.png"))
        whole_prompt = PROMPTS / f"{sid}_whole_prompt.txt"
        whole_prompt.write_text(sb.whole_prompt(template, script), encoding="utf-8")
        entry = {"story": sid, "split": story["split"],
                 "storyboard": {"path": rel(board), "sha256": media.sha256(board)},
                 "script": {"path": rel(script_path), "sha256": media.sha256(script_path)},
                 "panel_boxes": boxes,
                 "whole": {"prompt": rel(whole_prompt), "prompt_sha256": media.sha256(whole_prompt),
                           "prompt_words": len(whole_prompt.read_text(encoding="utf-8").split()),
                           "image": rel(board), "duration": 15,
                           "dialogue_words_en": sb.dialogue_words(script, [c["id"] for c in script["clips"]])},
                 "segments": []}
        seg_images = []
        for seg in story["segments"]:
            clips = seg["script_clips"]
            img = sb.compose_segment([panel_files[c - 1] for c in clips], [f"Panel {c}" for c in clips],
                                     INPUTS / sid / f"seg{seg['id']}_panels{'-'.join(map(str, clips))}.png")
            check_image_dims(img["file"], Path(img["file"]).read_bytes())
            seg_images.append(img["file"])
            prompt = PROMPTS / f"{sid}_seg{seg['id']}_prompt.txt"
            prompt.write_text(sb.segment_prompt(template, script, clips), encoding="utf-8")
            words = sb.dialogue_words(script, clips)
            entry["segments"].append({
                "segment": seg["id"], "clips": clips, "duration": seg["seconds"],
                "image": {"path": rel(img["file"]), "width": img["width"], "height": img["height"],
                          "aspect": img["aspect"], "sha256": img["sha256"]},
                "prompt": rel(prompt), "prompt_sha256": media.sha256(prompt),
                "prompt_words": len(prompt.read_text(encoding="utf-8").split()),
                "dialogue_words_en": words,
                "dialogue_words_per_s": round(words / seg["seconds"], 2)})
        entry["whole"]["dialogue_words_per_s"] = round(entry["whole"]["dialogue_words_en"] / 15, 2)
        manifest["stories"].append(entry)
        # preview: storyboard on top, segment images below (scaled to the same width)
        PREVIEW.mkdir(parents=True, exist_ok=True)
        ins = ["-i", str(board)] + sum((["-i", s] for s in seg_images), [])
        n = len(seg_images)
        chains = [f"[0:v]scale=1376:-2,pad=iw:ih+40:0:40:white,drawtext=fontfile={media.FONT}:"
                  f"text='{sid} storyboard (paper) -> {n} segment inputs':x=8:y=8:fontsize=24[top]"]
        for k in range(n):
            chains.append(f"[{k + 1}:v]scale={1376 // n - 8}:-2,pad={1376 // n}:260:(ow-iw)/2:(oh-ih)/2:white[s{k}]")
        graph = ";".join(chains) + ";" + "".join(f"[s{k}]" for k in range(n)) + \
            f"hstack=inputs={n}[row];[row]pad=1376:ih:0:0:white[row2];[top][row2]vstack[out]"
        subprocess.run([media.FFMPEG, "-v", "error", "-y", *ins, "-filter_complex", graph, "-map", "[out]",
                        "-q:v", "3", str(PREVIEW / f"{sid}_split_preview.jpg")], check=True, capture_output=True)
    OUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for e in manifest["stories"]:
        print(e["story"], "whole words", e["whole"]["dialogue_words_en"],
              [(s["segment"], s["duration"], s["image"]["width"], s["image"]["height"], s["image"]["aspect"],
                s["dialogue_words_per_s"], s["prompt_words"]) for s in e["segments"]])


if __name__ == "__main__":
    main()
