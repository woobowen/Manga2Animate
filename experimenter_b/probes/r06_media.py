"""R06 media: copy raw candidates into the repo, thumbnails, pool overview, spliced comparison videos.

Run from experimenter_b/ after r05_selection:  python3 -m probes.r06_media
Spliced videos are verified (frame count, seam frames) and objective-checked
(near-static share, audio level jump at each seam).  Outputs under media/W02/.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from m2a_b import media

B = Path(__file__).resolve().parents[1]
ROOT = B.parent
MED = B / "media/W02"
WORK = ROOT / "private_data/review/R06"


def cands():
    out = {}
    for f in sorted((B / "records/runs/W02").glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r.get("execution_status") == "SUCCEEDED":
            p = r["logical_job_id"].split("/")
            out[f"s{p[3][3:]}c{p[4][1:]}"] = {"file": ROOT / r["outputs"][0], "sha256": r["output_hashes"][0],
                                               "record": r}
    return out


def copy_raw(cs):
    MED.mkdir(parents=True, exist_ok=True)
    rows = []
    for cid, c in cs.items():
        dest = MED / c["file"].name
        if not dest.exists():
            shutil.copy2(c["file"], dest)
        assert media.sha256(dest) == c["sha256"], cid
        r = c["record"]
        rows.append({"id": cid, "file": dest.name, "sha256": c["sha256"], "task": r["provider_job_id"],
                     "seed": r["provider_echo"].get("seed"), "cost": r["actual_amount"],
                     "frames": media.probe(dest)["n_frames"],
                     "gen_seconds": (r["timing"]["updated_at"] - r["timing"]["created_at"]) if r["timing"].get("updated_at") else None})
    return rows


def sheets(cs):
    for cid, c in cs.items():
        info = media.probe(c["file"])
        fr = media.extract_frames(c["file"], media.plan_indices(info["n_frames"], info["fps"],
                                  media.SamplePlan("sheet", base_fps=2.0, first_last=True)), WORK / "sheets" / cid, width=320)
        media.contact_sheet(fr, MED / f"{cid}.sheet.jpg", cols=8, title=f"Love Hina split candidate {cid}")
    # overview: one row per candidate, 6 evenly spaced frames, grouped by segment
    for seg in (1, 2, 3):
        rows = []
        for cid in sorted(c for c in cs if c.startswith(f"s{seg}")):
            info = media.probe(cs[cid]["file"])
            n = info["n_frames"]
            picks = [{"index": int(round(i * (n - 1) / 5)), "t": round(int(round(i * (n - 1) / 5)) / info["fps"], 3), "why": ["ov"]}
                     for i in range(6)]
            fr = media.extract_frames(cs[cid]["file"], picks, WORK / "overview" / cid, width=320)
            for f in fr:
                f["label"] = f"{cid} {f['t']:.2f}s"
            rows += fr
        media.contact_sheet(rows, MED / f"pool_overview_seg{seg}.jpg", cols=6, title=f"Segment {seg}: candidates c1-c3 (rows)")


def splice_path(cs, path, name):
    res = media.splice([cs[c]["file"] for c in path], MED / "compare" / f"{name}.mp4")
    out = MED / "compare" / f"{name}.mp4"
    info = media.probe(out)
    prof = media.motion_profile(out)
    cuts = media.detect_cuts(prof, info["fps"])
    aud = media.audio_profile(out)
    jumps = [round(abs((media.level_at(aud, t - 0.25, t) or -120) - (media.level_at(aud, t, t + 0.25) or -120)), 2)
             for t in res["seams_s"]]
    return {"name": name, "path": path, "file": f"compare/{name}.mp4", "sha256": res["sha256"], "seams_s": res["seams_s"],
            "verify": res["verify"], "frames": info["n_frames"], "duration": round(info["duration"], 3),
            "static_ratio": media.static_summary(prof, info["fps"], cuts, 0.002)["static_ratio"],
            "audio_active": aud["active_ratio"] if aud else None, "seam_audio_jump_db": jumps}


def side_by_side(left, right, labels, out):
    graph = (f"[0:v]scale=640:360,drawtext=fontfile={media.FONT}:text='{labels[0]}':x=8:y=8:fontsize=24:fontcolor=yellow:box=1:boxcolor=black@0.6[l];"
             f"[1:v]scale=640:360,drawtext=fontfile={media.FONT}:text='{labels[1]}':x=8:y=8:fontsize=24:fontcolor=yellow:box=1:boxcolor=black@0.6[r];"
             "[l][r]hstack=inputs=2:shortest=0[v]")
    subprocess.run([media.FFMPEG, "-v", "error", "-y", "-i", str(left), "-i", str(right), "-filter_complex", graph,
                    "-map", "[v]", "-an", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(out)],
                   check=True, capture_output=True)


def main():
    cs = cands()
    raw = copy_raw(cs)
    sheets(cs)
    b1 = json.loads((B / "records/R05/b1.json").read_text(encoding="utf-8"))
    paths = {}
    for r in b1["methods"]:
        if r.get("path"):
            key = tuple(r["path"])
            paths.setdefault(key, []).append(r["method"])
    spliced = []
    for path, methods in paths.items():
        name = "path_" + "".join(c[-1] for c in path) + "__" + "_".join(path)     # same naming as r066_media (R06.6)
        spliced.append({**splice_path(cs, list(path), name), "methods": methods})
    b4 = json.loads((B / "records/R06/b4.json").read_text(encoding="utf-8"))
    pick = [r for r in b4["rows"] if r.get("pick")][0]["pick"]
    whole = B / "media/W01" / ("W01_D01_ref_c1__a2.mp4" if pick == "D01c1" else "W01_D01_ref_c2__a1.mp4")
    dp_split = [s for s in spliced if "dp" in s["methods"]][0]
    first_split = [s for s in spliced if "first" in s["methods"]][0]
    side_by_side(whole, MED / dp_split["file"], [f"whole K=2 pick ({pick})", "split K=3 DP"], MED / "compare/sbs_whole_vs_splitDP.mp4")
    side_by_side(MED / first_split["file"], MED / dp_split["file"], ["split first (K=1)", "split K=3 DP"], MED / "compare/sbs_first_vs_splitDP.mp4")
    out = {"raw_candidates": raw, "spliced": spliced, "whole_pick": pick,
           "side_by_side": ["compare/sbs_whole_vs_splitDP.mp4", "compare/sbs_first_vs_splitDP.mp4"],
           "note": "side-by-side previews are silent; listen to the individual files"}
    (B / "records/R06/media.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "raw_candidates"}, ensure_ascii=False, indent=1)[:2500])


if __name__ == "__main__":
    main()
