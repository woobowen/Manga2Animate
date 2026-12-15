"""Optical-flow motion and short-time anomaly cues (R06.2), CPU only (OpenCV DIS flow).

Per consecutive frame pair (grey, downscaled):
  diff      mean absolute grey difference (0..1)
  flow      DIS optical flow; `mag` = mean magnitude, `top` = mean of the top 5 % magnitudes
  residual  photometric error after warping frame t+1 back onto frame t with the flow:
            motion that the flow explains is removed, so what remains are appearances,
            disappearances, flicker and texture changes (a warping-error cue, cf. the temporal
            consistency / warping error used in video evaluation, and DVAR's flow-guided
            selection of suspicious windows)
Shot cuts (large histogram change) are legal and are excluded from anomaly scores.
Summaries: dynamic degree (share of pairs whose top-5 % flow exceeds a resolution-scaled
threshold, after VBench), longest static run, duplicated frames, and an instability series
(robust z-score of the residual) whose peaks give candidate windows for local re-review.
"""

from __future__ import annotations

import cv2
import numpy as np

W, H = 320, 180


def _grey(bgr):
    return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (W, H), interpolation=cv2.INTER_AREA)


def _hist(g):
    h = cv2.calcHist([g], [0], None, [32], [0, 256]).ravel()
    return h / max(1.0, h.sum())


def pair_series(frames, fps):
    """frames: list of BGR frames at the source rate.  Returns per-pair arrays (length T-1)."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    gs = [_grey(f) for f in frames]
    hs = [_hist(g) for g in gs]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    out = {k: [] for k in ("diff", "mag", "top", "residual", "hist")}
    for a, b, ha, hb in zip(gs, gs[1:], hs, hs[1:]):
        fl = dis.calc(a, b, None)                         # a(x) ~ b(x + flow)
        mag = np.hypot(fl[..., 0], fl[..., 1])
        warped = cv2.remap(b, xx + fl[..., 0], yy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inside = (xx + fl[..., 0] >= 0) & (xx + fl[..., 0] <= W - 1) & (yy + fl[..., 1] >= 0) & (yy + fl[..., 1] <= H - 1)
        res = np.abs(a.astype(np.float32) - warped.astype(np.float32))[inside]
        out["diff"].append(float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean() / 255))
        out["mag"].append(float(mag.mean()))
        out["top"].append(float(np.sort(mag.ravel())[-int(0.05 * mag.size):].mean()))
        out["residual"].append(float(res.mean() / 255) if res.size else 0.0)
        out["hist"].append(float(0.5 * np.abs(ha - hb).sum()))
    return {k: np.array(v) for k, v in out.items()} | {"fps": fps}


def cuts(series, hist_thresh=0.35, diff_thresh=0.12):
    """Indices i of pairs (i, i+1) that are shot cuts."""
    return [i for i, (h, d) in enumerate(zip(series["hist"], series["diff"])) if h > hist_thresh or d > diff_thresh]


def robust_z(x):
    x = np.asarray(x, float)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826 + 1e-6
    return (x - med) / mad


def windows(score, fps, k=3, smooth=3, min_gap_s=0.5, half_s=0.5, exclude=()):
    """Top-k peaks of a smoothed per-pair score (DVAR-style FMG-DFS on a single cue).
    Returns windows (t0, t1, peak_t, peak_value) in seconds, pairs in `exclude` ignored."""
    s = np.asarray(score, float).copy()
    for i in exclude:
        for j in range(max(0, i - 1), min(len(s), i + 2)):
            s[j] = -np.inf
    if smooth > 1:
        ker = np.ones(smooth) / smooth
        finite = np.where(np.isfinite(s), s, np.nan)
        pad = np.pad(np.nan_to_num(finite, nan=np.nanmin(finite) if np.isfinite(finite).any() else 0), smooth // 2, mode="edge")
        sm = np.convolve(pad, ker, mode="valid")[: len(s)]
        sm[~np.isfinite(s)] = -np.inf
    else:
        sm = s
    out, taken = [], []
    for i in np.argsort(-sm):
        if not np.isfinite(sm[i]) or len(out) >= k:
            break
        t = (i + 1) / fps
        if all(abs(t - u) >= min_gap_s for u in taken):
            taken.append(t)
            out.append((max(0.0, t - half_s), t + half_s, round(t, 3), float(sm[i])))
    return out


def summarize(series, cut_idx=None, dyn_thresh=None, static_eps=0.002):
    fps = series["fps"]
    cut_idx = cuts(series) if cut_idx is None else cut_idx
    keep = np.ones(len(series["diff"]), bool)
    keep[cut_idx] = False
    dyn_thresh = dyn_thresh if dyn_thresh is not None else 6.0 * min(W, H) / 256.0
    top = series["top"][keep]
    static = series["diff"] < static_eps
    runs, cur = [], 0
    for s in static:
        cur = cur + 1 if s else 0
        runs.append(cur)
    z = robust_z(np.where(keep, series["residual"], np.median(series["residual"])))
    return {"n_pairs": int(len(series["diff"])), "cuts_t": [round((i + 1) / fps, 3) for i in cut_idx],
            "dynamic_degree": float((top > dyn_thresh).mean()) if top.size else 0.0,
            "mean_flow": float(series["mag"][keep].mean()) if keep.any() else 0.0,
            "longest_static_s": round(max(runs + [0]) / fps, 3),
            "duplicate_pairs": int(static.sum()),
            "residual_mean": float(series["residual"][keep].mean()) if keep.any() else 0.0,
            "residual_p99": float(np.quantile(series["residual"][keep], 0.99)) if keep.any() else 0.0,
            "instability_max_z": float(z.max()) if z.size else 0.0,
            "windows": windows(z, fps, exclude=cut_idx)}
