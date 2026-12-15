"""OpenAI-compatible chat client for the ECNU API (ecnu-max etc.), standard library only.

Key and base URL come from the environment (ECNU_API_KEY, ECNU_BASE_URL); they are
never written to disk by this module. Every call returns the raw response so the
caller can log `model` (the routed backend, e.g. "deepseek-flash") and `usage`.

Probed 2026-12-11: ecnu-max answers as model "deepseek-flash" and reads images sent
as data URIs; it has no video input. ecnu-plus ("qwen4") ignored the image.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_BASE_URL = "https://chat.ecnu.edu.cn/open/api/v1"


def image_part(path) -> dict:
    path = Path(path)
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def chat(messages, model="ecnu-max", max_tokens=None, temperature=None, timeout=600,
         retries=2, api_key=None, base_url=None) -> dict:
    key = api_key or os.environ.get("ECNU_API_KEY")
    if not key:
        raise RuntimeError("ECNU_API_KEY is not set")
    url = (base_url or os.environ.get("ECNU_BASE_URL") or DEFAULT_BASE_URL).rstrip("/") + "/chat/completions"
    body = {"model": model, "messages": messages}
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if temperature is not None:
        body["temperature"] = temperature
    data = json.dumps(body).encode("utf-8")
    last = None
    for attempt in range(retries + 5):
        req = urllib.request.Request(url, data=data, method="POST", headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                out = json.loads(resp.read())
                out["_elapsed_s"] = round(time.time() - t0, 1)
                return out
        except urllib.error.HTTPError as e:
            last = RuntimeError(f"HTTP {e.code}: {e.read()[:500].decode('utf-8', 'replace')}")
            if e.code < 500 and e.code != 429:
                raise last
            if e.code == 429 and attempt < retries + 4:      # concurrency / rate limit: wait longer, retry more
                time.sleep(15 * (attempt + 1))
                continue
        except (urllib.error.URLError, TimeoutError) as e:
            last = e
        if attempt >= retries:
            break
        time.sleep(5 * (attempt + 1))
    raise last


def text_of(resp: dict) -> str:
    return resp["choices"][0]["message"]["content"] or ""
