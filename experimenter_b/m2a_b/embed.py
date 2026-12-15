"""Free objective proxies from the school multimodal embedding model (ecnu-embedding-vl).

Probed 2026-12-13: POST /embeddings with input=[{"image": data-uri} | {"text": str}]
returns 4096-d vectors in a shared text-image space (~120 tokens per 480 px frame).
These are proxies in the spirit of VBench's CLIP/DINO consistency scores, not the
official metrics: we call them by what they compute.

- panel_alignment: cosine between a storyboard panel and the frames of its unit
- text_alignment: cosine between a script clip description and the frames
- frame_consistency: mean cosine between consecutive sampled frames of one unit
- seam_similarity: cosine between the last frame(s) before and first frame(s) after a seam
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import mimetypes
import os
import time
import urllib.request
from pathlib import Path

MODEL = "ecnu-embedding-vl"


def cosine(a, b) -> float:
    num = sum(x * y for x, y in zip(a, b))
    den = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return num / den if den else 0.0


class Embedder:
    """Batched, cached embedding calls; every real request is logged with usage."""

    def __init__(self, cache_dir, call_log, batch=8, transport=None):
        self.cache_dir = Path(cache_dir)
        self.call_log = Path(call_log)
        self.batch = batch
        self.transport = transport

    def _post(self, inputs):
        if self.transport:
            return self.transport(inputs)
        key = os.environ["ECNU_API_KEY"]
        base = os.environ.get("ECNU_BASE_URL", "https://chat.ecnu.edu.cn/open/api/v1").rstrip("/")
        req = urllib.request.Request(base + "/embeddings", data=json.dumps({"model": MODEL, "input": inputs}).encode(),
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())

    @staticmethod
    def _item_key(item) -> str:
        if "text" in item:
            return hashlib.sha256(("text:" + item["text"]).encode()).hexdigest()
        return hashlib.sha256(("image:" + item["path_sha"]).encode()).hexdigest()

    def vectors(self, items) -> list:
        """items: [{"text": str} | {"image": path}] -> list of vectors (cached per item)."""
        prepared = []
        for it in items:
            if "image" in it:
                data = Path(it["image"]).read_bytes()
                prepared.append({"image": it["image"], "path_sha": hashlib.sha256(data).hexdigest(), "data": data})
            else:
                prepared.append({"text": it["text"]})
        out = [None] * len(prepared)
        todo = []
        for k, it in enumerate(prepared):
            f = self.cache_dir / f"{self._item_key(it)}.json"
            if f.exists():
                out[k] = json.loads(f.read_text())["embedding"]
            else:
                todo.append(k)
        for s in range(0, len(todo), self.batch):
            chunk = todo[s:s + self.batch]
            inputs = []
            for k in chunk:
                it = prepared[k]
                if "text" in it:
                    inputs.append({"text": it["text"]})
                else:
                    mime = mimetypes.guess_type(it["image"])[0] or "image/jpeg"
                    inputs.append({"image": f"data:{mime};base64," + base64.b64encode(it["data"]).decode()})
            t0 = time.time()
            resp = self._post(inputs)
            elapsed = round(time.time() - t0, 2)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            for k, d in zip(chunk, resp["data"]):
                out[k] = d["embedding"]
                (self.cache_dir / f"{self._item_key(prepared[k])}.json").write_text(json.dumps({"embedding": d["embedding"]}))
            self.call_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.call_log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"model": MODEL, "n_inputs": len(chunk), "usage": resp.get("usage"),
                                    "elapsed_s": elapsed, "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        return out


def mean(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 4) if xs else None


def unit_metrics(emb: Embedder, frame_files, panel_file=None, texts=()) -> dict:
    vecs = emb.vectors([{"image": f} for f in frame_files])
    res = {"frame_consistency": mean(cosine(a, b) for a, b in zip(vecs, vecs[1:]))}
    if panel_file:
        pv = emb.vectors([{"image": panel_file}])[0]
        res["panel_alignment"] = mean(cosine(pv, v) for v in vecs)
    if texts:
        tv = emb.vectors([{"text": t} for t in texts])
        res["text_alignment"] = mean(max(cosine(t, v) for v in vecs) for t in tv)
    return res


def seam_similarity(emb: Embedder, before_files, after_files) -> float:
    a = emb.vectors([{"image": f} for f in before_files])
    b = emb.vectors([{"image": f} for f in after_files])
    return round(cosine(a[-1], b[0]), 4)
