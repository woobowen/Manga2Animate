"""Seedance 2.0 cost estimates on Volcengine Ark (火山方舟), in CNY.

Source: https://ark.volcengine.com/docs/model-pricing (read 2026-12-11; the page
says it was updated 2026-05-27). Billing is per token:

    tokens ≈ (input_video_s + output_s) × width × height × fps / 1024
    cost   = unit_price(元 / 1M tokens) × tokens

The exact amount is usage.completion_tokens in the task result; this is an
estimate for reserving budget, never a substitute for the bill. Only successfully
generated videos are billed (failures from content review are not charged).

Pixel sizes: the official page gives prices "按 16:9、输出 5 秒估算" but no pixel
sizes. 1280×720 @24fps reproduces the official 720p examples exactly (4.97 / 2.48
元); 864×496 @24fps reproduces the 480p examples (2.31 / 1.16 元). Those sizes are
therefore inferred from the official prices, not read from a spec, and only the
16:9 entries are included. Re-check before a paid wave.
"""

from __future__ import annotations

PRICE_SOURCE = "https://ark.volcengine.com/docs/model-pricing (page updated 2026-05-27, read 2026-12-11)"
FPS = 24  # official 2.0 capability table: 输出帧率 24 fps

MODELS = {
    # key: (model id, {resolution: (元/M tokens without video input, with video input)})
    "seedance-2.0": ("doubao-seedance-2-0-260128", {"480p": (46.0, 28.0), "720p": (46.0, 28.0)}),
    "seedance-2.0-fast": ("doubao-seedance-2-0-fast-260128", {"480p": (37.0, 22.0), "720p": (37.0, 22.0)}),
    "seedance-2.0-mini": ("doubao-seedance-2-0-mini-260615", {"480p": (23.0, 14.0), "720p": (23.0, 14.0)}),
}

# 16:9 output sizes inferred from the official 5 s examples (see module docstring).
SIZES_16_9 = {"480p": (864, 496), "720p": (1280, 720)}

# Official 5 s, 16:9, no-video-input examples, used by the tests as a guard.
OFFICIAL_5S_EXAMPLES = {
    ("seedance-2.0", "480p"): 2.31, ("seedance-2.0", "720p"): 4.97,
    ("seedance-2.0-fast", "480p"): 1.86, ("seedance-2.0-fast", "720p"): 4.00,
    ("seedance-2.0-mini", "480p"): 1.16, ("seedance-2.0-mini", "720p"): 2.48,
}


def model_id(model: str) -> str:
    return MODELS[model][0]


# Observed bill (account task cgt-20261207221800-nlfr3, mini, 720p, 5 s): completion_tokens
# 108900 = 121 frames x 1280 x 720 / 1024, i.e. fps*seconds + 1 frames, while the pricing
# page's formula gives 108000. "observed" (default) is used for reservations; "official"
# reproduces the pricing page examples.
def estimate_tokens(resolution: str, output_seconds: float, input_video_seconds: float = 0.0,
                    method: str = "observed") -> int:
    w, h = SIZES_16_9[resolution]
    if method == "official":
        return round((input_video_seconds + output_seconds) * w * h * FPS / 1024)
    if method != "observed":
        raise ValueError("method must be 'observed' or 'official'")
    frames = round(output_seconds * FPS) + 1 + round(input_video_seconds * FPS)
    return round(frames * w * h / 1024)


def estimate_cost(model: str, resolution: str, output_seconds: float, input_video_seconds: float = 0.0,
                  method: str = "observed") -> dict:
    if model not in MODELS:
        raise KeyError(f"unknown model {model!r}; known: {', '.join(MODELS)}")
    prices = MODELS[model][1]
    if resolution not in prices:
        raise KeyError(f"{model} has no official price for {resolution} in this table")
    if not 4 <= output_seconds <= 15:
        raise ValueError("Seedance 2.0 output duration must be 4–15 s")
    no_video, with_video = prices[resolution]
    unit = with_video if input_video_seconds > 0 else no_video
    tokens = estimate_tokens(resolution, output_seconds, input_video_seconds, method)
    note = f"estimate ({method}); bill = usage.completion_tokens × unit price"
    if input_video_seconds > 0:
        note += "; video input has a per-resolution minimum token rule not modelled here"
    return {
        "model": model, "model_id": MODELS[model][0], "resolution": resolution,
        "output_seconds": output_seconds, "input_video_seconds": input_video_seconds,
        "tokens_estimate": tokens, "unit_price_cny_per_m_tokens": unit,
        "cost_cny": round(tokens * unit / 1_000_000, 4), "note": note,
    }


def unit_price(model_id: str, resolution: str, has_video_input: bool = False) -> float:
    for key, (mid, prices) in MODELS.items():
        if mid == model_id:
            return prices[resolution][1 if has_video_input else 0]
    raise KeyError(model_id)


def plan_cost(items) -> dict:
    """items: [{"label", "model", "resolution", "seconds", "count"}] → totals."""
    rows, total, seconds = [], 0.0, 0
    for it in items:
        one = estimate_cost(it["model"], it["resolution"], it["seconds"])
        sub = one["cost_cny"] * it["count"]
        rows.append({**it, "unit_cost_cny": one["cost_cny"], "subtotal_cny": round(sub, 2)})
        total += sub
        seconds += it["seconds"] * it["count"]
    return {"rows": rows, "video_tasks": sum(i["count"] for i in items),
            "output_seconds": seconds, "total_cny": round(total, 2), "source": PRICE_SOURCE}


def per_second_table() -> list:
    out = []
    for m in MODELS:
        for r in ("480p", "720p"):
            c5 = estimate_cost(m, r, 5)["cost_cny"]
            out.append({"model": m, "resolution": r, "cny_per_second": round(c5 / 5, 4),
                        "cny_per_15s": estimate_cost(m, r, 15)["cost_cny"]})
    return out
