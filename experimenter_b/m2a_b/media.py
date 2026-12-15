"""Video helpers built on ffmpeg/ffprobe and the Python standard library.

Everything here is local and free: metadata probe, exact-frame sampling plans,
frame extraction by decoded frame index (so every frame carries its true
timestamp), motion / near-static / cut profiles on small grey frames, an audio
RMS profile, labelled contact sheets and lossless-parameter splicing.

The motion numbers are proxies.  d(t) = mean |I(t) - I(t-1)| on 64x36 grey frames
in [0, 1]; it reacts to camera motion and compression and cannot show that an
action is correct.  Cut detection is heuristic and reported as such.
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
GREY_W, GREY_H = 64, 36


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, **kw)


def probe(path) -> dict:
    """Width, height, fps, decoded frame count, duration and audio presence."""
    out = _run([FFPROBE, "-v", "error", "-count_packets", "-show_entries",
                "stream=index,codec_type,width,height,r_frame_rate,nb_read_packets,sample_rate,channels",
                "-show_entries", "format=duration", "-of", "json", str(path)])
    info = json.loads(out.stdout)
    video = [s for s in info["streams"] if s["codec_type"] == "video"][0]
    audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
    num, den = video["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    return {
        "width": int(video["width"]), "height": int(video["height"]), "fps": fps,
        "n_frames": int(video["nb_read_packets"]),
        "duration": float(info["format"]["duration"]),
        "has_audio": bool(audio),
        "audio_sample_rate": int(audio[0]["sample_rate"]) if audio else None,
    }


# ---------------------------------------------------------------- sampling plans

@dataclass(frozen=True)
class SamplePlan:
    """How to pick frames for one judge question.

    base_fps        uniform rate over the whole clip
    first_last      always include the first and last decoded frame
    dense_fps       rate inside dense windows (key actions, seam ends)
    key_pad         seconds added on both sides of every key time
    seam_head/tail  seconds at the start/end of the clip sampled at dense_fps
    """
    name: str
    base_fps: float
    first_last: bool = True
    dense_fps: float = 0.0
    key_pad: float = 0.5
    seam_head: float = 0.0
    seam_tail: float = 0.0

    def describe(self) -> dict:
        return {k: getattr(self, k) for k in ("name", "base_fps", "first_last", "dense_fps",
                                              "key_pad", "seam_head", "seam_tail")}


PLAN_1FPS = SamplePlan("P1_1fps", base_fps=1.0, first_last=False)
PLAN_2FPS_DENSE = SamplePlan("P2_2fps_dense8", base_fps=2.0, first_last=True, dense_fps=8.0, key_pad=0.5)
PLAN_SEAM_TAIL = SamplePlan("S_tail_0.75s_8fps", base_fps=0.0, first_last=False, dense_fps=8.0, seam_tail=0.75)
PLAN_SEAM_HEAD = SamplePlan("S_head_0.75s_8fps", base_fps=0.0, first_last=False, dense_fps=8.0, seam_head=0.75)


def plan_indices(n_frames: int, fps: float, plan: SamplePlan, key_times=(), window=None) -> list[dict]:
    """Frame indices chosen by `plan`, deduplicated, each with the reasons it was picked.

    `window` = (t0, t1) restricts sampling to part of a longer video (used to cut a
    pseudo-segment out of an existing whole clip).  Times are in seconds of the file.
    """
    lo = 0 if window is None else max(0, int(math.ceil(window[0] * fps - 1e-6)))
    hi = n_frames - 1 if window is None else min(n_frames - 1, int(math.floor(window[1] * fps - 1e-6)))
    if hi < lo:
        return []
    picks: dict[int, set] = {}

    def add(i, why):
        if lo <= i <= hi:
            picks.setdefault(i, set()).add(why)

    def add_range(t0, t1, rate, why):
        if rate <= 0:
            return
        step = fps / rate
        k = 0
        while True:
            i = int(round(t0 * fps + k * step))
            if i > t1 * fps + 1e-6:
                break
            add(i, why)
            k += 1

    t_lo, t_hi = lo / fps, hi / fps
    if plan.base_fps > 0:
        # sample at the centre of each 1/base_fps interval, as upstream review probes did
        step = 1.0 / plan.base_fps
        t = t_lo + step / 2
        while t <= t_hi + 1e-9:
            add(int(round(t * fps)), "base")
            t += step
    if plan.first_last:
        add(lo, "first")
        add(hi, "last")
    for kt in key_times:
        add_range(max(t_lo, kt - plan.key_pad), min(t_hi, kt + plan.key_pad), plan.dense_fps, "key")
    if plan.seam_head > 0:
        add_range(t_lo, min(t_hi, t_lo + plan.seam_head), plan.dense_fps, "seam_head")
        add(lo, "seam_head")
    if plan.seam_tail > 0:
        add_range(max(t_lo, t_hi - plan.seam_tail), t_hi, plan.dense_fps, "seam_tail")
        add(hi, "seam_tail")
    return [{"index": i, "t": round(i / fps, 4), "why": sorted(picks[i])} for i in sorted(picks)]


def extract_frames(path, picks, out_dir, width=480, quality=4) -> list[dict]:
    """Decode the video once and write exactly the requested frame indices as JPEG.

    Returns the picks with `file` added.  Timestamps are index / fps of the decoded
    stream, so they are true frame times rather than seek targets.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not picks:
        return []
    expr = "+".join(f"eq(n\\,{p['index']})" for p in picks)
    with tempfile.TemporaryDirectory() as tmp:
        _run([FFMPEG, "-v", "error", "-i", str(path), "-vf",
              f"select='{expr}',scale={width}:-2", "-fps_mode", "passthrough",
              "-q:v", str(quality), str(Path(tmp) / "f_%04d.jpg")])
        files = sorted(Path(tmp).glob("f_*.jpg"))
        if len(files) != len(picks):
            raise RuntimeError(f"expected {len(picks)} frames, got {len(files)} from {path}")
        result = []
        for p, f in zip(picks, files):
            dest = out_dir / f"t{p['t']:07.3f}_n{p['index']:04d}.jpg"
            shutil.move(str(f), dest)
            result.append({**p, "file": str(dest)})
    return result


# ---------------------------------------------------------------- motion profile

def grey_frames(path, w=GREY_W, h=GREY_H):
    # passthrough: one output frame per decoded frame, whatever the timestamps
    proc = subprocess.Popen([FFMPEG, "-v", "error", "-i", str(path), "-fps_mode", "passthrough", "-f", "rawvideo",
                             "-pix_fmt", "gray", "-s", f"{w}x{h}", "-"], stdout=subprocess.PIPE)
    size = w * h
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield buf
    finally:
        proc.stdout.close()
        proc.wait()


def _hist(buf, bins=16):
    hst = [0] * bins
    for v in buf:
        hst[v * bins // 256] += 1
    n = len(buf)
    return [x / n for x in hst]


def motion_profile(path) -> dict:
    """Per-transition mean absolute grey difference d(t) and histogram change.

    d[k] compares decoded frame k+1 with frame k.  Values in [0, 1].
    """
    prev = prev_h = None
    d, hd = [], []
    for buf in grey_frames(path):
        h = _hist(buf)
        if prev is not None:
            d.append(sum(abs(a - b) for a, b in zip(buf, prev)) / (255.0 * len(buf)))
            hd.append(0.5 * sum(abs(a - b) for a, b in zip(h, prev_h)))
        prev, prev_h = buf, h
    return {"d": d, "hist": hd}


def detect_cuts(profile, fps, d_thresh=0.12, hist_thresh=0.30, min_gap_s=0.4) -> list[dict]:
    """Heuristic hard-cut detector: a transition is a cut when the grey difference
    or the histogram change is far above its neighbourhood.  Returns cut times
    (the time of the first frame of the new shot)."""
    d, hd = profile["d"], profile["hist"]
    cuts = []
    for k in range(len(d)):
        lo, hi = max(0, k - 6), min(len(d), k + 7)
        neigh = sorted(d[lo:k] + d[k + 1:hi]) or [0.0]
        med = neigh[len(neigh) // 2]
        strong = (d[k] >= d_thresh and d[k] >= 3 * med + 0.02) or hd[k] >= hist_thresh
        if strong:
            t = (k + 1) / fps
            if cuts and t - cuts[-1]["t"] < min_gap_s:
                if d[k] > cuts[-1]["d"]:
                    cuts[-1] = {"t": round(t, 4), "frame": k + 1, "d": round(d[k], 4), "hist": round(hd[k], 4)}
                continue
            cuts.append({"t": round(t, 4), "frame": k + 1, "d": round(d[k], 4), "hist": round(hd[k], 4)})
    return cuts


def static_summary(profile, fps, cuts, thresh=0.01) -> dict:
    """Near-static transitions (d < thresh), excluding cut transitions."""
    d = profile["d"]
    cut_k = {c["frame"] - 1 for c in cuts}
    flags = [(dk < thresh) and (k not in cut_k) for k, dk in enumerate(d)]
    runs, start = [], None
    for k, f in enumerate(flags + [False]):
        if f and start is None:
            start = k
        elif not f and start is not None:
            runs.append((start, k))
            start = None
    longest = max(runs, key=lambda r: r[1] - r[0], default=None)
    usable = len(d) - len(cut_k)
    return {
        "threshold": thresh,
        "static_ratio": round(sum(flags) / usable, 4) if usable else None,
        "longest_static_s": round((longest[1] - longest[0]) / fps, 3) if longest else 0.0,
        "longest_static_at": [round(longest[0] / fps, 3), round(longest[1] / fps, 3)] if longest else None,
        "mean_motion": round(sum(dk for k, dk in enumerate(d) if k not in cut_k) / usable, 5) if usable else None,
        "runs_over_1s": [[round(a / fps, 3), round(b / fps, 3)] for a, b in runs if (b - a) / fps >= 1.0],
    }


# ---------------------------------------------------------------- audio profile

def audio_profile(path, sr=16000, win_s=0.05, speech_db=-35.0) -> dict | None:
    """RMS level per window (dBFS) from a mono 16 kHz decode.

    `active_ratio` is the share of windows above `speech_db`; it counts music and
    effects as well as speech and is only a coverage proxy.
    """
    try:
        raw = _run([FFMPEG, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
                    "-f", "s16le", "-"]).stdout
    except subprocess.CalledProcessError:
        return None
    if not raw:
        return None
    pcm = array.array("h")
    pcm.frombytes(raw[: len(raw) // 2 * 2])
    n = int(sr * win_s)
    levels = []
    for i in range(0, len(pcm) - n + 1, n):
        seg = pcm[i:i + n]
        rms = math.sqrt(sum(x * x for x in seg) / n) / 32768.0
        levels.append(round(20 * math.log10(rms), 2) if rms > 0 else -120.0)
    active = [lv > speech_db for lv in levels]
    gaps, start = [], None
    for k, a in enumerate(active + [True]):
        if not a and start is None:
            start = k
        elif a and start is not None:
            gaps.append((start * win_s, k * win_s))
            start = None
    longest_gap = max(gaps, key=lambda g: g[1] - g[0], default=None)
    return {
        "window_s": win_s, "speech_db": speech_db, "levels_db": levels,
        "active_ratio": round(sum(active) / len(active), 4) if active else 0.0,
        "longest_quiet_s": round(longest_gap[1] - longest_gap[0], 3) if longest_gap else 0.0,
        "longest_quiet_at": [round(longest_gap[0], 3), round(longest_gap[1], 3)] if longest_gap else None,
    }


def level_at(profile, t0, t1) -> float | None:
    """Mean dB level of the windows inside [t0, t1)."""
    if not profile:
        return None
    w = profile["window_s"]
    vals = profile["levels_db"][int(t0 / w): max(int(t0 / w) + 1, int(t1 / w))]
    return round(sum(vals) / len(vals), 2) if vals else None


# ---------------------------------------------------------------- sheets & splicing

def contact_sheet(frames, out_path, cols=6, title=None, label_key="t", font=FONT) -> str:
    """Tile already-extracted frames (same size) with their timestamps burnt in."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for k, fr in enumerate(frames):
            label = fr.get("label") or f"{fr[label_key]:.2f}s"
            label = label.replace(":", "\\:").replace("'", "")
            _run([FFMPEG, "-v", "error", "-i", fr["file"], "-vf",
                  f"drawtext=fontfile={font}:text='{label}':x=6:y=6:fontsize=22:fontcolor=yellow:"
                  "box=1:boxcolor=black@0.6:boxborderw=4", str(Path(tmp) / f"l_{k:04d}.jpg")])
        rows = math.ceil(len(frames) / cols)
        vf = f"tile={cols}x{rows}:padding=4:color=white"
        if title:
            t = title.replace(":", "\\:").replace("'", "")
            vf += f",pad=iw:ih+40:0:40:white,drawtext=fontfile={font}:text='{t}':x=8:y=8:fontsize=24:fontcolor=black"
        _run([FFMPEG, "-v", "error", "-y", "-framerate", "1", "-i", str(Path(tmp) / "l_%04d.jpg"),
              "-vf", vf, "-frames:v", "1", "-q:v", "3", str(out_path)])
    return str(out_path)


def splice(clips, out_path, width=1280, height=720, fps=24, verify=True) -> dict:
    """Concatenate clips (video + audio) with one re-encode; returns seam times.

    Cross-platform rules (ffmpeg 6/7, Linux/Windows):
    - every input's timestamps are reset to start at 0 (setpts/asetpts);
    - the fps filter is applied only when an input's frame rate differs, so CFR
      inputs keep every frame (no drop/duplicate from double conversion);
    - each input's audio is resampled, padded and trimmed to exactly its video
      duration, so the concat filter never shifts the next clip;
    - an input without audio gets silence of the same length.
    Seam times are cumulative decoded frame counts / fps.  With `verify`, the
    output frame count must equal the sum of inputs, and the frames on both sides
    of every seam must match the last/first frame of the corresponding inputs.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    infos = [probe(c) for c in clips]
    inputs, chains, labels, extra = [], [], "", 0
    for k, (c, info) in enumerate(zip(clips, infos)):
        inputs += ["-i", str(c)]
    for k, (c, info) in enumerate(zip(clips, infos)):
        vdur = info["n_frames"] / info["fps"]
        vf = "setpts=PTS-STARTPTS"
        if abs(info["fps"] - fps) > 1e-6:
            vf += f",fps={fps}"
        if (info["width"], info["height"]) != (width, height):
            vf += f",scale={width}:{height}"
        chains.append(f"[{k}:v]{vf},setsar=1,format=yuv420p[v{k}]")
        if info["has_audio"]:
            src = f"[{k}:a]"
        else:
            inputs += ["-f", "lavfi", "-t", f"{vdur:.6f}", "-i", "anullsrc=r=48000:cl=stereo"]
            src = f"[{len(clips) + extra}:a]"
            extra += 1
        chains.append(f"{src}aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                      f"asetpts=PTS-STARTPTS,apad,atrim=0:{vdur:.6f},asetpts=PTS-STARTPTS[a{k}]")
        labels += f"[v{k}][a{k}]"
    graph = ";".join(chains) + f";{labels}concat=n={len(clips)}:v=1:a=1[v][a]"
    _run([FFMPEG, "-v", "error", "-y", *inputs, "-filter_complex", graph, "-map", "[v]", "-map", "[a]",
          "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
          "-c:a", "aac", "-b:a", "192k", str(out_path)])
    seams, n = [], 0
    for info in infos[:-1]:
        n += info["n_frames"]
        seams.append({"frame": n, "t": round(n / fps, 4)})
    res = {"file": str(out_path), "sha256": sha256(out_path), "seams_s": [s["t"] for s in seams],
           "seam_frames": [s["frame"] for s in seams],
           "inputs": [{"file": str(c), "sha256": sha256(c), **i} for c, i in zip(clips, infos)]}
    if verify:
        res["verify"] = verify_splice(out_path, clips, res["seam_frames"])
        if not res["verify"]["ok"]:
            raise RuntimeError(f"splice verification failed: {res['verify']}")
    return res


def _frame_diff(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) / (255.0 * len(a))


def verify_splice(out_path, clips, seam_frames, tol=0.03) -> dict:
    """Frame count equals the sum of inputs, and each seam is where the content switches.

    Compares small grey frames: output frame seam-1 vs the previous clip's last frame
    and output frame seam vs the next clip's first frame (re-encode noise < tol).
    """
    out = list(grey_frames(out_path))
    ins = [list(grey_frames(c)) for c in clips]
    expected = sum(len(f) for f in ins)
    checks = []
    for k, s in enumerate(seam_frames):
        if s >= len(out):
            checks.append({"seam_frame": s, "ok": False, "reason": "output too short"})
            continue
        before = _frame_diff(out[s - 1], ins[k][-1])
        after = _frame_diff(out[s], ins[k + 1][0])
        checks.append({"seam_frame": s, "before_diff": round(before, 4), "after_diff": round(after, 4),
                       "ok": before < tol and after < tol})
    return {"ok": len(out) == expected and all(c["ok"] for c in checks), "output_frames": len(out),
            "expected_frames": expected, "seams": checks}
