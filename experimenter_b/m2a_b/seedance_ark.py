"""Seedance 2.0 on Volcengine Ark (火山方舟): request building and ledger-tracked calls.

Facts used here come from the official Ark docs read on 2026-12-11
(ark.volcengine.com/region:cn-beijing/docs/seedance-2-0, docs 82379/1520757,
82379/1521309, cancel/delete API). Items the fetched pages only gave in summarised
form are marked "unverified" and are checked as warnings, not hard errors.

Differences from upstream `src/video_models.py::SeedanceBackend` (B0):
  * upstream posts to BytePlus (ark.ap-southeast.bytepluses.com) with model
    `dreamina-seedance-2-0-260128`; mainland Ark uses
    https://ark.cn-beijing.volces.com/api/v3 and `doubao-seedance-2-0-260128`.
  * upstream always sends one `reference_image` (the whole storyboard) through an
    ImgBB public URL; Ark also accepts `data:image/<fmt>;base64,...`, so no image
    host is needed. Sending a URL instead is still supported.
  * upstream has no first_frame / last_frame / return_last_frame path for
    Seedance; those are what multi-segment pools and conditioned_on chains need.

Network code below is a thin urllib client. As of this commit it has NOT been run
against the real API (no key, no budget yet): status NOT_RUN.
"""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import re
import socket
import urllib.error
import urllib.request
from pathlib import Path

from . import pricing

BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
TASKS_PATH = "/contents/generations/tasks"

RESOLUTIONS = {
    "doubao-seedance-2-0-260128": {"480p", "720p", "1080p"},  # 4k exists but is out of scope here
    "doubao-seedance-2-0-fast-260128": {"480p", "720p"},
    "doubao-seedance-2-0-mini-260615": {"480p", "720p"},
}
RATIOS = {"21:9", "16:9", "4:3", "1:1", "3:4", "9:16", "adaptive"}
MODES = {"text", "first_frame", "first_last_frame", "reference"}
IMAGE_FORMATS = {"jpeg", "png", "webp", "bmp", "tiff", "gif", "heic", "heif"}
MAX_REFERENCE_IMAGES = 9
MAX_IMAGE_BYTES = 30 * 1024 * 1024
MAX_BODY_BYTES = 64 * 1024 * 1024
# unverified (summarised doc): Chinese ≤ 500 characters, English ≤ 1000 words.
PROMPT_LIMIT_ZH_CHARS = 500
PROMPT_LIMIT_EN_WORDS = 1000


class RequestError(ValueError):
    pass


# ------------------------------------------------------------------ inputs
MIN_SIDE, MAX_SIDE = 300, 6000          # summarised doc: each side in [300, 6000] px
MIN_ASPECT, MAX_ASPECT = 0.4, 2.5       # summarised doc: width/height in [0.4, 2.5]


def image_size(raw: bytes):
    """(width, height) for PNG or JPEG bytes, else None. No imaging library needed."""
    if raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        return int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")
    if raw[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(raw):
            if raw[i] != 0xFF:
                i += 1
                continue
            marker = raw[i + 1]
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                i += 2
                continue
            seg = int.from_bytes(raw[i + 2:i + 4], "big")
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                return int.from_bytes(raw[i + 7:i + 9], "big"), int.from_bytes(raw[i + 5:i + 7], "big")
            i += 2 + seg
    return None


def check_image_dims(name, raw):
    size = image_size(raw)
    if size is None:
        return
    w, h = size
    if not (MIN_SIDE <= w <= MAX_SIDE and MIN_SIDE <= h <= MAX_SIDE):
        raise RequestError(f"{name}: {w}x{h}, each side must be {MIN_SIDE}-{MAX_SIDE} px")
    if not MIN_ASPECT <= w / h <= MAX_ASPECT:
        raise RequestError(f"{name}: aspect {w / h:.2f} outside [{MIN_ASPECT}, {MAX_ASPECT}]; pad or re-tile it")


def image_ref(image) -> str:
    """http(s) URL / data URI pass through; a local path becomes a data URI."""
    text = str(image)
    if text.startswith(("http://", "https://", "data:", "asset://")):
        return text
    path = Path(text)
    raw = path.read_bytes()
    if len(raw) > MAX_IMAGE_BYTES:
        raise RequestError(f"{path.name}: {len(raw)} bytes > 30 MB image limit")
    check_image_dims(path.name, raw)
    mime = mimetypes.guess_type(path.name)[0] or ""
    fmt = mime.split("/")[-1].lower() if mime.startswith("image/") else ""
    if fmt == "jpg":
        fmt = "jpeg"
    if fmt not in IMAGE_FORMATS:
        raise RequestError(f"{path.name}: unsupported image format {mime or path.suffix!r}")
    return f"data:image/{fmt};base64,{base64.b64encode(raw).decode('ascii')}"


def prompt_warnings(prompt: str) -> list:
    warns = []
    zh = len(re.findall(r"[一-鿿]", prompt))
    words = len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", prompt))
    if zh > PROMPT_LIMIT_ZH_CHARS:
        warns.append(f"prompt has {zh} Chinese characters (> {PROMPT_LIMIT_ZH_CHARS}, unverified doc limit)")
    if words > PROMPT_LIMIT_EN_WORDS:
        warns.append(f"prompt has ~{words} English words (> {PROMPT_LIMIT_EN_WORDS}, unverified doc limit); "
                     "upstream's ref prompt embeds the whole script JSON, check whether Ark truncates or rejects")
    return warns


def build_create_payload(*, model, prompt, mode, images=(), duration=15, resolution="720p",
                         ratio="16:9", generate_audio=True, watermark=False,
                         return_last_frame=False, execution_expires_after=None) -> dict:
    """Pure function: same inputs → same payload (and same input hash).

    images: for mode "reference" a list (1..9); "first_frame" one item;
    "first_last_frame" exactly [first, last]; "text" none. Modes are mutually
    exclusive on Seedance 2.0, so they are not mixed here.
    """
    if model not in RESOLUTIONS:
        raise RequestError(f"unknown model id {model!r}")
    if mode not in MODES:
        raise RequestError(f"mode must be one of {sorted(MODES)}")
    if resolution not in RESOLUTIONS[model]:
        raise RequestError(f"{model} does not offer {resolution}")
    if ratio not in RATIOS:
        raise RequestError(f"ratio {ratio!r} not in {sorted(RATIOS)}")
    if not (duration == -1 or (isinstance(duration, int) and 4 <= duration <= 15)):
        raise RequestError("duration must be an integer 4–15, or -1 (model decides)")
    if not prompt or not prompt.strip():
        raise RequestError("empty prompt")

    images = list(images)
    expected = {"text": (0, 0), "first_frame": (1, 1), "first_last_frame": (2, 2),
                "reference": (1, MAX_REFERENCE_IMAGES)}[mode]
    if not expected[0] <= len(images) <= expected[1]:
        raise RequestError(f"mode {mode} needs {expected[0]}..{expected[1]} images, got {len(images)}")

    content = [{"type": "text", "text": prompt}]
    if mode == "first_frame":
        roles = ["first_frame"]
    elif mode == "first_last_frame":
        roles = ["first_frame", "last_frame"]
    else:
        roles = ["reference_image"] * len(images)
    for img, role in zip(images, roles):
        content.append({"type": "image_url", "image_url": {"url": image_ref(img)}, "role": role})

    payload = {
        "model": model, "content": content, "resolution": resolution, "ratio": ratio,
        "duration": duration, "generate_audio": bool(generate_audio),
        "watermark": bool(watermark), "return_last_frame": bool(return_last_frame),
    }
    if execution_expires_after is not None:
        if not 3600 <= execution_expires_after <= 259200:
            raise RequestError("execution_expires_after must be 3600–259200 s")
        payload["execution_expires_after"] = int(execution_expires_after)
    body = json.dumps(payload).encode("utf-8")
    if len(body) > MAX_BODY_BYTES:
        raise RequestError(f"request body {len(body)} bytes > 64 MB")
    return payload


def payload_hash(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def describe(payload: dict) -> dict:
    """Dry-run view: what actually goes in, without dumping base64 blobs."""
    parts = []
    for c in payload["content"]:
        if c["type"] == "text":
            parts.append({"type": "text", "chars": len(c["text"]), "warnings": prompt_warnings(c["text"])})
        else:
            url = c["image_url"]["url"]
            src = url[:40] + "..." if url.startswith("data:") else url
            parts.append({"type": "image_url", "role": c["role"], "source": src,
                          "sha256_16": hashlib.sha256(url.encode()).hexdigest()[:16]})
    return {k: v for k, v in payload.items() if k != "content"} | {"content": parts,
                                                                    "input_hash": payload_hash(payload)}


def model_key(model_id: str) -> str:
    for key, (mid, _) in pricing.MODELS.items():
        if mid == model_id:
            return key
    raise RequestError(f"no price entry for {model_id}")


def estimate(payload: dict) -> dict:
    d = payload["duration"]
    if d == -1:
        d = 15  # reserve for the longest possible output
    return pricing.estimate_cost(model_key(payload["model"]), payload["resolution"], d)


# ------------------------------------------------------------------ client
class ArkClient:
    """Minimal Ark task client. `transport(method, url, body|None, headers, timeout)`
    can be swapped for tests; the default uses urllib. NOT_RUN against the real API."""

    def __init__(self, api_key, base_url=BASE_URL, transport=None, timeout=60):
        if not api_key:
            raise RequestError("ARK_API_KEY is not set")
        self._key = api_key
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.transport = transport or self._urllib

    @staticmethod
    def _urllib(method, url, body, headers, timeout):
        req = urllib.request.Request(url, data=body, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                return e.code, json.loads(raw or b"{}")
            except json.JSONDecodeError:
                return e.code, {"raw": raw[:500].decode("utf-8", "replace")}

    def _call(self, method, path, payload=None):
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        return self.transport(method, self.base + path, body, headers, self.timeout)

    def create(self, payload):
        return self._call("POST", TASKS_PATH, payload)

    def get(self, task_id):
        return self._call("GET", f"{TASKS_PATH}/{task_id}")

    def cancel(self, task_id):
        """Only queued tasks can be cancelled; on finished tasks this deletes the record."""
        return self._call("DELETE", f"{TASKS_PATH}/{task_id}")

    def list(self, page_size=50, status=None):
        q = f"?page_num=1&page_size={page_size}" + (f"&filter.status={status}" if status else "")
        return self._call("GET", TASKS_PATH + q)


# ------------------------------------------------------------------ tracked calls
def submit_tracked(client, ledger, payload, *, logical_job_id, **ledger_fields):
    """reserve → create → record task id. Returns (attempt_id, task_id).

    A timeout / connection drop on create leaves SUBMIT_UNCERTAIN: the provider may
    or may not have created the task, so nothing is resubmitted automatically.
    """
    est = estimate(payload)
    attempt = ledger.reserve(
        logical_job_id=logical_job_id, operation="video", reserved_amount=est["cost_cny"],
        model_version=payload["model"], input_hash=payload_hash(payload),
        output_seconds=est["output_seconds"], image_count=sum(c["type"] == "image_url" for c in payload["content"]),
        input_video_seconds=0, **ledger_fields)
    try:
        status, data = client.create(payload)
    except (socket.timeout, TimeoutError, urllib.error.URLError, ConnectionError) as e:
        ledger.mark_submit_uncertain(attempt, f"create call did not return: {e!r}")
        raise
    if status == 200 and data.get("id"):
        ledger.mark_submitted(attempt, data["id"])
        return attempt, data["id"]
    if 400 <= status < 500:
        # Rejected at the door with an error body: no task was created.
        ledger.release(attempt, f"HTTP {status}: {json.dumps(data, ensure_ascii=False)[:300]}")
        raise RequestError(f"create rejected: HTTP {status} {data}")
    ledger.mark_submit_uncertain(attempt, f"HTTP {status} without task id: {str(data)[:300]}")
    raise RequestError(f"create returned HTTP {status}; reconcile with the task list before retrying")


def finish_from_task(ledger, attempt_id, task: dict, unit_price_cny_per_m: float, output_hash=None):
    """Book a terminal task result. Billing = usage.completion_tokens × unit price;
    only succeeded videos are billed per the official pricing page."""
    status = task.get("status")
    mapping = {"succeeded": "SUCCEEDED", "failed": "FAILED", "cancelled": "CANCELLED", "expired": "EXPIRED"}
    if status not in mapping:
        raise RequestError(f"task {task.get('id')} is not terminal: {status}")
    tokens = (task.get("usage") or {}).get("completion_tokens")
    if status == "succeeded":
        if tokens is None:
            ledger.finish(attempt_id, "SUCCEEDED", cost_status="UNKNOWN", output_hash=output_hash)
        else:
            ledger.finish(attempt_id, "SUCCEEDED", actual_amount=round(tokens * unit_price_cny_per_m / 1e6, 4),
                          cost_status="ACTUAL", billing_units=tokens, output_hash=output_hash)
    else:
        err = task.get("error") or {}
        # Not charged per pricing page only for review-type failures; other failures stay UNKNOWN
        # until the bill confirms, so the reservation keeps counting.
        review = any(s in str(err.get("code", "")) for s in ("Sensitive", "PolicyViolation", "Risk"))
        ledger.finish(attempt_id, mapping[status],
                      actual_amount=0.0 if review else None,
                      cost_status="NOT_CHARGED" if review else "UNKNOWN",
                      failure_reason=f"{err.get('code')}: {err.get('message')}")


def main(argv=None):
    """Dry run only: build the request, print what goes in and the estimated cost."""
    import argparse
    ap = argparse.ArgumentParser(description="Build a Seedance request offline (no network).")
    ap.add_argument("--model", default="doubao-seedance-2-0-260128", choices=sorted(RESOLUTIONS))
    ap.add_argument("--mode", default="reference", choices=sorted(MODES))
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--image", action="append", default=[])
    ap.add_argument("--duration", type=int, default=15)
    ap.add_argument("--resolution", default="720p")
    ap.add_argument("--return-last-frame", action="store_true")
    args = ap.parse_args(argv)
    payload = build_create_payload(
        model=args.model, prompt=Path(args.prompt_file).read_text(encoding="utf-8"), mode=args.mode,
        images=args.image, duration=args.duration, resolution=args.resolution,
        return_last_frame=args.return_last_frame)
    print(json.dumps({"dry_run": True, "request": describe(payload), "estimate": estimate(payload)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
