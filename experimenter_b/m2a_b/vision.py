"""Zero-API visual evaluation: DINOv2 storyboard matching with temporal order (R06.2).

Generalises the R06 audit prototype (audit.py, DINOv2-small ONNX, two panels per clip):

* references come from the *original* storyboard listed in plans/segment_inputs.json
  (lossless PNG + panel boxes, SHA-256 checked), not from a JPEG preview; any number of
  panels per clip (2 for a split segment, 6 for a whole clip);
* frames are decoded at a fixed rate with real timestamps;
* similarity of a frame to a panel: global (CLS cosine) or local (patch tokens, symmetric
  mean of nearest-neighbour cosines = a Chamfer similarity, as in the audit);
* ordered alignment: frames are cut into M contiguous runs, run m matched to panel m, each
  run at least `min_run` frames; dynamic programming finds the cut points maximising the
  frame-averaged similarity (the audit enumerated one cut point; this is the M-panel case).
  Ablations: unordered (each frame takes its best panel), reversed time (order control);
* local evidence: per-patch best similarity to the matched panel gives a heat map of the
  regions of a frame that have no counterpart in the storyboard.

Heavy dependencies (numpy, opencv-python-headless, onnxruntime) are optional for the rest
of the package; install them from requirements-vision.txt.  Model files are not committed;
their SHA-256 are pinned in MODELS and checked on load.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

B = Path(__file__).resolve().parents[1]
ROOT = B.parent
MODEL_DIR = Path(os.environ.get("M2A_MODEL_DIR", ROOT.parent / "models"))
MODELS = {   # name -> (relative path, sha256, source)
    "dinov2-small-q": ("dinov2-small/model_quantized.onnx",
                       "7cfc69bd1874d20b9dbecdab057f21aeac7b90c2f560bd0fb66af86c78024f62",
                       "https://huggingface.co/onnx-community/dinov2-small-ONNX (onnx/model_quantized.onnx)"),
    "dinov2-small": ("dinov2-small/model.onnx",
                     "6266c3cd72db6953cecdcbfeab9422a9f783d96f1a4e296ba70ffbac43b54a18",
                     "https://huggingface.co/onnx-community/dinov2-small-ONNX (onnx/model.onnx)"),
}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
PATCH = 14


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_path(name) -> Path:
    rel, sha, src = MODELS[name]
    p = MODEL_DIR / rel
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; download from {src}")
    if sha256_file(p) != sha:
        raise ValueError(f"{p}: SHA-256 mismatch (expected {sha})")
    return p


def session(path, threads=6):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), sess_options=opt, providers=["CPUExecutionProvider"])


# ---------------------------------------------------------------- frames

def read_frames(path, fps=4.0, start=0.0, end=None):
    """Decode every frame and keep those nearest to t = start, start+1/fps, ...  -> (times, BGR frames)."""
    cap = cv2.VideoCapture(str(path))
    src = cap.get(cv2.CAP_PROP_FPS) or 24.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = n / src if end is None else end
    want = {}
    t = start
    while t < end - 1e-6:
        want.setdefault(min(n - 1, int(round(t * src))), t)
        t += 1.0 / fps
    times, frames, i = [], [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            times.append(i / src)
            frames.append(fr)
        i += 1
    cap.release()
    return times, frames


def read_all(path):
    """All frames (BGR) and the source frame rate."""
    cap = cv2.VideoCapture(str(path))
    src = cap.get(cv2.CAP_PROP_FPS) or 24.0
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out, src


# ---------------------------------------------------------------- storyboard references

@dataclass
class Panel:
    index: int                 # 1-based panel number in the storyboard
    box: tuple                 # x, y, w, h in the storyboard image
    image: np.ndarray          # BGR crop


def storyboard_panels(story_id, segment=None, inputs_json=B / "plans/segment_inputs.json"):
    """Panels of a story (all) or of one segment, cropped from the lossless storyboard with the
    recorded boxes.  The storyboard SHA-256 must match segment_inputs.json."""
    data = json.loads(Path(inputs_json).read_text(encoding="utf-8"))
    st = next(s for s in data["stories"] if s["story"] == story_id)
    sb = ROOT / st["storyboard"]["path"]
    if sha256_file(sb) != st["storyboard"]["sha256"]:
        raise ValueError(f"storyboard {sb} does not match segment_inputs.json")
    img = cv2.imread(str(sb), cv2.IMREAD_COLOR)
    boxes = st["panel_boxes"]
    idx = range(1, len(boxes) + 1)
    if segment is not None:
        idx = next(g for g in st["segments"] if g["segment"] == segment)["clips"]
    out = []
    for i in idx:
        b = boxes[i - 1]
        out.append(Panel(i, (b["x"], b["y"], b["w"], b["h"]), img[b["y"]:b["y"] + b["h"], b["x"]:b["x"] + b["w"]].copy()))
    return out


# ---------------------------------------------------------------- DINOv2 features

class Dino:
    """DINOv2 ONNX feature extractor.  mode: 'square' = resize to 224x224 (audit prototype);
    'aspect' = short side 224, both sides multiples of 14 (no distortion).  gray=True feeds
    a 3-channel grey image (manga references are monochrome; ablation)."""

    def __init__(self, name="dinov2-small-q", mode="aspect", short=224, gray=False, threads=6):
        self.name, self.mode, self.short, self.gray = name, mode, short, gray
        self.sess = session(model_path(name), threads)

    def prep(self, bgr):
        img = bgr
        if self.gray:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        if self.mode == "square":
            W = H = self.short
        else:
            s = self.short / min(h, w)
            W, H = max(PATCH, int(round(w * s / PATCH)) * PATCH), max(PATCH, int(round(h * s / PATCH)) * PATCH)
        x = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
        return x, (H // PATCH, W // PATCH)

    def __call__(self, bgr):
        """-> dict(cls=(D,), patches=(N, D), grid=(rows, cols)); all L2-normalised."""
        x, grid = self.prep(bgr)
        y = self.sess.run(None, {"pixel_values": x})[0][0]
        y = y / np.maximum(1e-8, np.linalg.norm(y, axis=1, keepdims=True))
        return {"cls": y[0], "patches": y[1:], "grid": grid}


def similarity(f, r, kind="patch"):
    """Frame feature f vs reference feature r.  patch: symmetric mean nearest-neighbour cosine."""
    if kind == "cls":
        return float(f["cls"] @ r["cls"])
    a = f["patches"] @ r["patches"].T
    return float((a.max(1).mean() + a.max(0).mean()) / 2)


def box_patches(feat, box, shape):
    """Indices of the patch tokens whose centres fall inside box (x0, y0, x1, y1) of an image of `shape`."""
    rows, cols = feat["grid"]
    h, w = shape[:2]
    x0, y0, x1, y1 = box
    ys = (np.arange(rows) + 0.5) * h / rows
    xs = (np.arange(cols) + 0.5) * w / cols
    m = ((ys[:, None] >= y0) & (ys[:, None] <= y1)) & ((xs[None, :] >= x0) & (xs[None, :] <= x1))
    return np.flatnonzero(m.ravel())


def region_similarity(f, r, idx_f, idx_r):
    """Patch Chamfer similarity restricted to two patch subsets (e.g. the person boxes)."""
    if len(idx_f) == 0 or len(idx_r) == 0:
        return None
    a = f["patches"][idx_f] @ r["patches"][idx_r].T
    return float((a.max(1).mean() + a.max(0).mean()) / 2)


def patch_map(f, r):
    """Per frame-patch best cosine to the reference patches, as a (rows, cols) map in [-1, 1]."""
    a = f["patches"] @ r["patches"].T
    return a.max(1).reshape(f["grid"])


# ---------------------------------------------------------------- ordered alignment

def ordered_align(S, min_run=2):
    """S: (T, M) similarities of T frames to M panels in story order.  Contiguous runs, run m ->
    panel m, each >= min_run frames.  Returns score (frame mean), cut indices and per-panel means."""
    S = np.asarray(S, float)
    T, M = S.shape
    if T < M * min_run:
        min_run = max(1, T // M)
    C = np.vstack([np.zeros((1, M)), np.cumsum(S, 0)])          # prefix sums
    NEG = -1e18
    D = np.full((M, T + 1), NEG)                                 # D[m, t]: frames [0, t) covered by panels 0..m
    arg = np.zeros((M, T + 1), int)
    for t in range(min_run, T + 1):
        D[0, t] = C[t, 0]
    for m in range(1, M):
        for t in range((m + 1) * min_run, T + 1):
            best, bs = NEG, 0
            for s in range(m * min_run, t - min_run + 1):
                v = D[m - 1, s] + C[t, m] - C[s, m]
                if v > best:
                    best, bs = v, s
            D[m, t], arg[m, t] = best, bs
    cuts, t = [], T
    for m in range(M - 1, 0, -1):
        s = arg[m, t]
        cuts.append(int(s))
        t = s
    cuts = cuts[::-1]
    bounds = [0] + cuts + [T]
    per = [float(S[bounds[m]:bounds[m + 1], m].mean()) for m in range(M)]
    return {"score": float(D[M - 1, T] / T), "cuts": cuts, "per_panel": per}


def unordered(S):
    """Each frame takes its best panel (no order, no contiguity); also panel coverage."""
    S = np.asarray(S, float)
    best = S.argmax(1)
    return {"score": float(S.max(1).mean()), "coverage": float(len(set(best.tolist())) / S.shape[1])}


def order_scores(S, min_run=2):
    """Ordered score, reversed-time score and their gap (an order sensitivity check)."""
    fwd = ordered_align(S, min_run)
    rev = ordered_align(np.asarray(S)[::-1], min_run)
    un = unordered(S)
    return {**fwd, "reverse": rev["score"], "order_gap": fwd["score"] - rev["score"],
            "unordered": un["score"], "coverage": un["coverage"]}


def clip_vs_storyboard(dino, video, panels, fps=4.0, min_run=2, ref_feats=None):
    """Full matching of one clip against its panels.  Returns per-frame matrices and summaries."""
    times, frames = read_frames(video, fps)
    refs = ref_feats or [dino(p.image) for p in panels]
    feats = [dino(fr) for fr in frames]
    out = {"times": times, "panels": [p.index for p in panels]}
    for kind in ("cls", "patch"):
        S = np.array([[similarity(f, r, kind) for r in refs] for f in feats])
        out[kind] = {"matrix": S.round(5).tolist(), **order_scores(S, min_run)}
        out[kind]["cut_times"] = [round(times[c], 3) for c in out[kind]["cuts"]]
    out["_feats"], out["_refs"], out["_frames"] = feats, refs, frames
    return out
