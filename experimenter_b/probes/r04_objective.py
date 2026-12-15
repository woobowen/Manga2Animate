"""R04 objective: per-candidate local metrics and free embedding proxies (not used for selection)."""
import json
from pathlib import Path

from m2a_b import embed, media
from probes.r06_media import cands

B = Path(__file__).resolve().parents[1]
ROOT = B.parent
EMB = embed.Embedder(ROOT / "private_data/review/embed_cache", B / "records/embed_calls.jsonl")
SCRIPT = json.loads((ROOT / "private_data/m2a_eval/lovehina/ours_gemini/script.json").read_text(encoding="utf-8"))
TEXT = {c["id"]: c["description"] for c in SCRIPT["clips"]}
PANEL = {k: ROOT / f"private_data/inputs/lovehina/panel{k}.png" for k in range(1, 7)}


def main():
    rows = []
    for cid, c in cands().items():
        seg = int(cid[1])
        clips = [2 * seg - 1, 2 * seg]
        info = media.probe(c["file"])
        prof = media.motion_profile(c["file"])
        cuts = media.detect_cuts(prof, info["fps"])
        stt = media.static_summary(prof, info["fps"], cuts, 0.002)
        aud = media.audio_profile(c["file"])
        fr = media.extract_frames(c["file"], media.plan_indices(info["n_frames"], info["fps"], media.SamplePlan("obj2fps", base_fps=2.0, first_last=False)),
                                  ROOT / "private_data/review/R04/obj" / cid, width=480)
        vecs = EMB.vectors([{"image": f["file"]} for f in fr])
        pv = EMB.vectors([{"image": str(PANEL[k])} for k in clips])
        tv = EMB.vectors([{"text": TEXT[k]} for k in clips])
        rows.append({"id": cid, "frames": info["n_frames"], "duration": round(info["duration"], 3), "cuts": [x["t"] for x in cuts],
                     "static_ratio": stt["static_ratio"], "longest_static_s": stt["longest_static_s"], "mean_motion": stt["mean_motion"],
                     "audio_active": aud["active_ratio"] if aud else None, "longest_quiet_s": aud["longest_quiet_s"] if aud else None,
                     "panel_alignment": embed.mean(max(embed.cosine(p, v) for p in pv) for v in vecs),
                     "text_alignment": embed.mean(max(embed.cosine(t, v) for v in vecs) for t in tv),
                     "frame_consistency": embed.mean(embed.cosine(a, b) for a, b in zip(vecs, vecs[1:]))})
        print(rows[-1])
    out = B / "records/R04"
    out.mkdir(parents=True, exist_ok=True)
    (out / "objective.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
