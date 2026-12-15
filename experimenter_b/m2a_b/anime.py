"""Anime-domain detectors and character identity on CPU (R06.2).

* Face / person detection: DeepGHS YOLOv8 ONNX models (MIT licence), trained on anime images
  -- https://huggingface.co/deepghs/anime_face_detection , .../anime_person_detection.
  Pre/post-processing follows dghs-imgutils (imgutils/generic/yolo.py): RGB/255, resize to
  max side 640 aligned to 32, NMS IoU 0.7, confidence threshold from the model's threshold.json.
* Character identity: CCIP (Contrastive Anime Character Image Pre-Training), DeepGHS
  ccip-v2-caformer_s36-10 ONNX (openrail licence).  Two crops show the same character when the
  metric model's difference is <= its published threshold (metrics.json).  It is trained on
  single-character illustrations, so we only feed person crops.

Used for: where the characters are (regions for local feature matching and evidence), whether
the expected characters are present, and whether a character's identity stays stable inside a
clip and across a seam (EntityBench separates 'should appear / appears / consistent').
"""

from __future__ import annotations

import json
import math

import cv2
import numpy as np

from .vision import MODEL_DIR, session, sha256_file

DETECTORS = {   # name -> (dir, sha256 of model.onnx)
    "face": ("anime_face", "fd860b650a4377046842c3cd80d01b0b408bdfbdb4acee5759630f82c6ef04a9"),
    "person": ("anime_person", "6da88929438cd442e31e45ff4f934dd2d7eb9cf7a423c22885d650ee52550f90"),
}
CCIP_DIR = "ccip"
CCIP_SHA = {"model_feat.onnx": "484ad463f569ab95308cf47e91ba358b01c40bc53289b90b950b94fcde7f2628",
            "model_metrics.onnx": "272eef9fe10b61e4d61fc17583c4eddf9b5a515a33e3638bc14276330a9144a5"}


def _checked(path, sha):
    if sha256_file(path) != sha:
        raise ValueError(f"{path}: SHA-256 mismatch")
    return path


class Detector:
    def __init__(self, kind="face", max_size=640, iou=0.7, conf=None, threads=6):
        d, sha = DETECTORS[kind]
        self.sess = session(_checked(MODEL_DIR / d / "model.onnx", sha), threads)
        self.labels = json.loads((MODEL_DIR / d / "labels.json").read_text())
        self.conf = conf if conf is not None else json.loads((MODEL_DIR / d / "threshold.json").read_text())["threshold"]
        self.max_size, self.iou, self.kind = max_size, iou, kind

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        r = min(self.max_size / w, self.max_size / h, 1.0)
        nw, nh = int(math.ceil(w * r / 32) * 32), int(math.ceil(h * r / 32) * 32)
        x = cv2.resize(bgr, (nw, nh))[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        out = self.sess.run(None, {"images": x})[0][0]           # (4 + classes, anchors)
        scores = out[4:].max(0)
        keep = scores > self.conf
        if not keep.any():
            return []
        bx, sc = out[:4, keep].T, scores[keep]
        xyxy = np.stack([bx[:, 0] - bx[:, 2] / 2, bx[:, 1] - bx[:, 3] / 2, bx[:, 0] + bx[:, 2] / 2, bx[:, 1] + bx[:, 3] / 2], 1)
        xywh = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in xyxy]
        idx = cv2.dnn.NMSBoxes(xywh, sc.tolist(), self.conf, self.iou)
        res = []
        for i in np.array(idx).reshape(-1):
            x0, y0, x1, y1 = xyxy[i]
            res.append({"box": [int(np.clip(x0 * w / nw, 0, w)), int(np.clip(y0 * h / nh, 0, h)),
                                int(np.clip(x1 * w / nw, 0, w)), int(np.clip(y1 * h / nh, 0, h))],
                        "score": float(sc[i]), "label": self.kind})
        return sorted(res, key=lambda d: -d["score"])


class CCIP:
    MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
    STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

    def __init__(self, threads=6):
        d = MODEL_DIR / CCIP_DIR
        self.feat = session(_checked(d / "model_feat.onnx", CCIP_SHA["model_feat.onnx"]), threads)
        self.metric = session(_checked(d / "model_metrics.onnx", CCIP_SHA["model_metrics.onnx"]), threads)
        self.threshold = json.loads((d / "metrics.json").read_text())["threshold"]

    def features(self, crops):
        xs = []
        for c in crops:
            x = cv2.resize(c, (384, 384), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32) / 255.0
            xs.append(((x - self.MEAN) / self.STD).transpose(2, 0, 1))
        return self.feat.run(None, {"input": np.stack(xs).astype(np.float32)})[0]

    def differences(self, feats):
        """Pairwise difference matrix (lower = more similar); same character if <= self.threshold."""
        return self.metric.run(None, {"input": np.asarray(feats, np.float32)})[0]


def crop(bgr, box, pad=0.1):
    x0, y0, x1, y1 = box
    h, w = bgr.shape[:2]
    px, py = int((x1 - x0) * pad), int((y1 - y0) * pad)
    return bgr[max(0, y0 - py):min(h, y1 + py), max(0, x0 - px):min(w, x1 + px)]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
