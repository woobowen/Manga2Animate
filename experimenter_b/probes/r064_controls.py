"""R06.4: constructed controls for checking detectors independently of the selection data.

Every one of the 9 real candidates is passed through the same pipeline (decode -> optional
edit -> libx264 CRF 18, silent) so that the only difference between a control and its
'orig' twin is the edit.  Labels are known by construction:

  orig            no edit (re-encoded like the others)                      should NOT be flagged
  benign_crf32    stronger compression (CRF 32)                             should NOT be flagged
  benign_zoom     centre crop 94 % and rescale (legal reframing)            should NOT be flagged
  benign_tone     brightness +0.04, contrast x1.05                          should NOT be flagged
  reverse         whole clip played backwards                               should be flagged (order)
  missing_action  frames after the panel-1 -> panel-2 change replaced by a  should be flagged (action / panel missing)
                  loop of the panel-1 part (duration unchanged)
  local_glitch    a 22 % x 31 % patch from another segment pasted for 8 frames should be flagged at that time and place
                  (0.33 s) at a seeded random time / position
  freeze          one frame repeated for 1.0 s in the middle (duration kept)  should be flagged (static / duplicate)

The panel change time comes from the DINOv2 ordered alignment of the original (R06.2 C2).
Videos go to private_data/review/R064/ (not committed); records/R064/controls.json is the manifest.
R07: --story kick|elf3 writes records/R07/<story>/controls.json (videos under private_data/review/R07/<story>/controls/),
with the panel change time from records/R07/<story>/vision.json.  Same edits, same seed rule.
Run with the vision venv:  python -m probes.r064_controls [--story lovehina]
"""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path

import cv2
import numpy as np

from m2a_b import vision as V
from probes.pools import Pool

B = V.B
OUT = B / "records/R064"
WORK = V.ROOT / "private_data/review/R064"
CANDS = [f"s{p}c{k}" for p in (1, 2, 3) for k in (1, 2, 3)]
VIDEO = {c: B / f"media/W02/W02_lovehina_split_seg{c[1]}_c{c[3]}__a1.mp4" for c in CANDS}
KINDS = ["orig", "benign_crf32", "benign_zoom", "benign_tone", "reverse", "missing_action", "local_glitch", "freeze"]
EXPECT = {"orig": False, "benign_crf32": False, "benign_zoom": False, "benign_tone": False,
          "reverse": True, "missing_action": True, "local_glitch": True, "freeze": True}


def write(frames, fps, path, crf=18):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
                          "-i", "-", "-an", "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(path)],
                         stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError(f"ffmpeg failed for {path}")


def panel_change_t(cand, vision_json):
    if "configs" in vision_json:                                   # R06.2 record (Love Hina)
        return vision_json["configs"]["C2_default"]["clips"][cand]["patch"]["cut_t"]
    return vision_json["candidates"][cand]["patch"]["cut_t"][0]   # R07 record


def setup(story):
    """Story-specific paths; Love Hina keeps the R06.4 locations."""
    global OUT, WORK, CANDS, VIDEO
    if story == "lovehina":
        return json.loads((B / "records/R062/vision.json").read_text(encoding="utf-8"))
    P = Pool(story)
    OUT, WORK = P.dir, V.ROOT / "private_data/review/R07" / story / "controls"
    cands = P.candidates()
    CANDS = sorted(cands)
    VIDEO = {c: cands[c]["file"] for c in CANDS}
    vj = json.loads((P.dir / "vision.json").read_text(encoding="utf-8"))
    vj["video_sha256"] = {c: cands[c]["sha256"] for c in CANDS}
    return vj


def make(cand, kind, frames, fps, rng, donors, change_t):
    n = len(frames)
    label = {"kind": kind, "expected_flag": EXPECT[kind], "window": None, "region": None}
    out = [f.copy() for f in frames]
    crf = 18
    if kind == "benign_crf32":
        crf = 32
    elif kind == "benign_zoom":
        h, w = frames[0].shape[:2]
        dy, dx = int(h * 0.03), int(w * 0.03)
        out = [cv2.resize(f[dy:h - dy, dx:w - dx], (w, h), interpolation=cv2.INTER_AREA) for f in frames]
    elif kind == "benign_tone":
        out = [np.clip(f.astype(np.float32) * 1.05 + 0.04 * 255 - 0.05 * 128, 0, 255).astype(np.uint8) for f in frames]
    elif kind == "reverse":
        out = out[::-1]
        label["window"] = [0.0, n / fps]
    elif kind == "missing_action":
        k = max(6, int(round(change_t * fps)))
        loop = frames[:k]
        out = [loop[i % k] for i in range(n)]
        label["window"] = [round(k / fps, 3), round(n / fps, 3)]
    elif kind == "local_glitch":
        h, w = frames[0].shape[:2]
        L = 8
        start = rng.randint(int(0.2 * n), int(0.8 * n) - L)
        ph, pw = int(0.31 * h), int(0.22 * w)
        y, x = rng.randint(0, h - ph), rng.randint(0, w - pw)
        donor = donors[rng.randrange(len(donors))]
        dy, dx = rng.randint(0, h - ph), rng.randint(0, w - pw)
        patch = donor[dy:dy + ph, dx:dx + pw]
        for i in range(start, start + L):
            out[i][y:y + ph, x:x + pw] = patch
        label["window"] = [round(start / fps, 3), round((start + L) / fps, 3)]
        label["region"] = [x, y, x + pw, y + ph]
    elif kind == "freeze":
        L = int(round(fps))
        start = n // 2 - L // 2
        for i in range(start, start + L):
            out[i] = frames[start].copy()
        label["window"] = [round(start / fps, 3), round((start + L) / fps, 3)]
    return out, crf, label


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--story", default="lovehina")
    vj = setup(ap.parse_args().story)
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261214)
    clips = {c: V.read_all(VIDEO[c]) for c in CANDS}
    manifest = []
    for c in CANDS:
        frames, fps = clips[c]
        donors = [clips[o][0][len(clips[o][0]) // 2] for o in CANDS if o[1] != c[1]]
        for kind in KINDS:
            out, crf, label = make(c, kind, frames, fps, rng, donors, panel_change_t(c, vj))
            path = WORK / f"{c}__{kind}.mp4"
            write(out, fps, path, crf)
            manifest.append({"id": f"{c}__{kind}", "source": c, "source_sha256": vj["video_sha256"][c], **label,
                             "file": str(path.relative_to(V.ROOT)), "sha256": V.sha256_file(path), "frames": len(out), "fps": fps})
        print(c, "done", flush=True)
    (OUT / "controls.json").write_text(json.dumps({"seed": 20261214, "kinds": KINDS, "expected_flag": EXPECT,
                                                   "controls": manifest}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    # contact sheet of one example per kind (s1c1), for the report
    tiles = []
    for kind in KINDS:
        m = next(x for x in manifest if x["source"] == CANDS[0] and x["kind"] == kind)
        fr, fps = V.read_all(V.ROOT / m["file"])
        t = (m["window"][0] + 0.1) if m["window"] else 1.0
        img = cv2.resize(fr[min(len(fr) - 1, int(t * fps))], (320, 180))
        if m["region"]:
            x0, y0, x1, y1 = [v / 4 for v in m["region"]]
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 255), 2)
        cv2.putText(img, f"{kind} t={t:.2f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        tiles.append(img)
    sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    (OUT / "assets").mkdir(exist_ok=True)
    cv2.imwrite(str(OUT / f"assets/controls_{CANDS[0]}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
