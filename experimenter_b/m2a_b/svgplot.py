"""Tiny dependency-free SVG charts (scatter with labels / error bars, grouped lines) for reports."""

from __future__ import annotations

import html
import math

PALETTE = ["#2563eb", "#d97706", "#059669", "#dc2626", "#7c3aed", "#0891b2", "#be185d", "#4b5563"]


def _ticks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=raw)
    start = math.floor(lo / step) * step
    out, v = [], start
    while True:                      # last tick must cover the maximum
        out.append(round(v, 10))
        if v >= hi - 1e-9:
            break
        v += step
    return out


def scatter(points, path, title, xlabel, ylabel, width=760, height=460, series_key="series", lines=False):
    """points: dicts with x, y, label, optional yerr (lo, hi) and series.  Writes an SVG file."""
    ml, mr, mt, mb = 70, 250, 44, 56
    xs = [p["x"] for p in points]
    ys = [p["y"] for p in points] + [p["yerr"][0] for p in points if p.get("yerr")] + [p["yerr"][1] for p in points if p.get("yerr")]
    xt, yt = _ticks(min(xs), max(xs)), _ticks(min(ys), max(ys))
    x0, x1, y0, y1 = xt[0], xt[-1], yt[0], yt[-1]
    W, H = width - ml - mr, height - mt - mb
    X = lambda v: ml + (v - x0) / (x1 - x0 or 1) * W
    Y = lambda v: mt + H - (v - y0) / (y1 - y0 or 1) * H
    series = []
    for p in points:
        s = p.get(series_key, "")
        if s not in series:
            series.append(s)
    color = {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(series)}
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif" font-size="12">',
         f'<rect width="{width}" height="{height}" fill="white"/>',
         f'<text x="{ml}" y="24" font-size="15" font-weight="bold">{html.escape(title)}</text>']
    for v in xt:
        o.append(f'<line x1="{X(v):.1f}" y1="{mt}" x2="{X(v):.1f}" y2="{mt + H}" stroke="#e5e7eb"/>')
        o.append(f'<text x="{X(v):.1f}" y="{mt + H + 16}" text-anchor="middle">{v:g}</text>')
    for v in yt:
        o.append(f'<line x1="{ml}" y1="{Y(v):.1f}" x2="{ml + W}" y2="{Y(v):.1f}" stroke="#e5e7eb"/>')
        o.append(f'<text x="{ml - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:g}</text>')
    o.append(f'<rect x="{ml}" y="{mt}" width="{W}" height="{H}" fill="none" stroke="#9ca3af"/>')
    o.append(f'<text x="{ml + W / 2}" y="{height - 14}" text-anchor="middle">{html.escape(xlabel)}</text>')
    o.append(f'<text transform="translate(18,{mt + H / 2}) rotate(-90)" text-anchor="middle">{html.escape(ylabel)}</text>')
    if lines:
        for s in series:
            pts = sorted((p for p in points if p.get(series_key, "") == s), key=lambda p: p["x"])
            if len(pts) > 1:
                d = " ".join(f"{X(p['x']):.1f},{Y(p['y']):.1f}" for p in pts)
                o.append(f'<polyline points="{d}" fill="none" stroke="{color[s]}" stroke-width="1.5"/>')
    for p in points:
        c = color[p.get(series_key, "")]
        if p.get("yerr"):
            o.append(f'<line x1="{X(p["x"]):.1f}" y1="{Y(p["yerr"][0]):.1f}" x2="{X(p["x"]):.1f}" y2="{Y(p["yerr"][1]):.1f}" stroke="{c}"/>')
        shape = p.get("shape", "circle")
        if shape == "square":
            o.append(f'<rect x="{X(p["x"]) - 5:.1f}" y="{Y(p["y"]) - 5:.1f}" width="10" height="10" fill="{c}"/>')
        else:
            o.append(f'<circle cx="{X(p["x"]):.1f}" cy="{Y(p["y"]):.1f}" r="5" fill="{c}"/>')
        if p.get("label"):
            o.append(f'<text x="{X(p["x"]) + 7:.1f}" y="{Y(p["y"]) - 6:.1f}" font-size="11">{html.escape(p["label"])}</text>')
    for i, s in enumerate(series):
        if s:
            yy = mt + 10 + 18 * i
            o.append(f'<circle cx="{ml + W + 16}" cy="{yy}" r="5" fill="{color[s]}"/>')
            o.append(f'<text x="{ml + W + 26}" y="{yy + 4}">{html.escape(s)}</text>')
    o.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(o))
    return path
