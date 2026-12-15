"""Segment inputs for split generation: panel boxes, per-segment storyboards and prompts.

The upstream storyboard is one image with labelled panels on white gutters.  We
find the panel rectangles from white gutters (rows/columns that are almost
entirely white), crop the panels of one segment, place them side by side with
their original labels ("Panel 3", "Panel 4"), and build the prompt from the
unchanged upstream template with only that segment's clips.  Clip ids are kept,
so the labels in the image and the ids in the script still agree.

Only ffmpeg and the standard library are used.  Every output carries hashes.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from . import media

SCRIPT_PLACEHOLDER = "<script>"


def _grey_full(path):
    out = subprocess.run([media.FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "json", str(path)], check=True, capture_output=True)
    s = json.loads(out.stdout)["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    raw = subprocess.run([media.FFMPEG, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         check=True, capture_output=True).stdout
    assert len(raw) == w * h, (len(raw), w, h)
    return w, h, raw


def _bands(flags, min_len):
    """Maximal runs of True in `flags` at least `min_len` long, as (start, end_exclusive)."""
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    return out


def detect_panels(path, white=235, gutter_frac=0.995, min_panel=150) -> list[dict]:
    """Panel rectangles in reading order (row-major), each {x, y, w, h}.

    A row (column) is a gutter when at least `gutter_frac` of its pixels are lighter
    than `white`.  Panel borders are drawn lines, so every column crossing a panel
    has dark border pixels and is not a gutter even if the panel interior is white.
    """
    w, h, raw = _grey_full(path)
    row_white = [sum(1 for x in range(w) if raw[y * w + x] >= white) / w for y in range(h)]
    row_bands = _bands([f < gutter_frac for f in row_white], min_panel)
    panels = []
    for (y0, y1) in row_bands:
        col_white = []
        for x in range(w):
            col = raw[y0 * w + x: y1 * w + x: w]
            col_white.append(sum(1 for v in col if v >= white) / len(col))
        for (x0, x1) in _bands([f < gutter_frac for f in col_white], min_panel):
            panels.append({"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0})
    return panels


def crop(path, box, out_path) -> str:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([media.FFMPEG, "-v", "error", "-y", "-i", str(path), "-vf",
                    f"crop={box['w']}:{box['h']}:{box['x']}:{box['y']}", str(out_path)],
                   check=True, capture_output=True)
    return str(out_path)


def compose_segment(panel_files, labels, out_path, gap=24, margin=20, label_h=44,
                    font=media.FONT) -> dict:
    """Panels side by side on white, each with its label underneath (upstream style).

    Panels are scaled to the height of the tallest one so the layout stays a row.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sizes = [_size(p) for p in panel_files]
    target_h = max(hh for _, hh in sizes)
    inputs, chains, stack = [], [], ""
    for k, p in enumerate(panel_files):
        inputs += ["-i", str(p)]
        lab = labels[k].replace(":", "\\:")
        chains.append(
            f"[{k}:v]scale=-2:{target_h},pad=iw+{gap}:ih+{label_h}:{gap // 2}:0:white,"
            f"drawtext=fontfile={font}:text='{lab}':x=(w-text_w)/2:y=h-{label_h}+8:fontsize=26:fontcolor=black[p{k}]")
        stack += f"[p{k}]"
    graph = ";".join(chains) + f";{stack}hstack=inputs={len(panel_files)},pad=iw+{2 * margin}:ih+{2 * margin}:{margin}:{margin}:white[out]"
    subprocess.run([media.FFMPEG, "-v", "error", "-y", *inputs, "-filter_complex", graph, "-map", "[out]",
                    str(out_path)], check=True, capture_output=True)
    w, h = _size(out_path)
    return {"file": str(out_path), "width": w, "height": h, "aspect": round(w / h, 3),
            "sha256": media.sha256(out_path)}


def _size(path):
    out = subprocess.run([media.FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "json", str(path)], check=True, capture_output=True)
    s = json.loads(out.stdout)["streams"][0]
    return int(s["width"]), int(s["height"])


def fill_template(template_text: str, script: dict) -> str:
    """Exactly how the frozen D01 prompt was made: replace the placeholder."""
    if template_text.count(SCRIPT_PLACEHOLDER) != 1:
        raise ValueError("template must contain the script placeholder once")
    return template_text.replace(SCRIPT_PLACEHOLDER, json.dumps(script, ensure_ascii=False))


def segment_prompt(template_text: str, script: dict, clip_ids) -> str:
    """Upstream template + script restricted to `clip_ids` (characters kept whole)."""
    clip_ids = list(clip_ids)
    clips = [c for c in script["clips"] if c["id"] in clip_ids]
    if [c["id"] for c in clips] != clip_ids:
        raise ValueError(f"clips {clip_ids} not found in order in script")
    return fill_template(template_text, {"characters": script["characters"], "clips": clips})


def whole_prompt(template_text: str, script: dict) -> str:
    return fill_template(template_text, script)


def dialogue_words(script: dict, clip_ids) -> int:
    """English-ish word count of all quoted dialogue in the given clips."""
    import re
    n = 0
    for c in script["clips"]:
        if c["id"] in clip_ids:
            for m in re.finditer(r"Dialogue\([^)]*\):((?:\s*'(?:[^']|'(?=[a-z]))*')+)", c["description"]):
                n += len(re.findall(r"[A-Za-z぀-ヿ一-鿿]+(?:'[a-z]+)?|[぀-ヿ]", m.group(1)))
    return n
