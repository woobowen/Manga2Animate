"""R06.6: real audio-video comparison of the paths chosen by the different selectors, and the blind
questionnaire pack (human scores stay blank).

Paths (no new generation; the 9 existing W02 candidates are spliced with their own audio):
  111  first generated candidate per segment (no review)
  211  Phase-2 report path (J2+J1 DP, split A; also independent / greedy)
  321  DINOv2 ordered-patch per-segment pick (all ablation configs agree); J3+J1 DP on split B
  331  J3+J1 DP on split A (after the J3 escalation resolved s2c1 / s2c3)
Every splice is verified (frame count, seam frames) and its seams are measured (audio level jump,
grey-frame difference across the cut).  Splices: media/W02/compare/ (committed, private repo).

Questionnaire: the same four videos renamed to random codes (seeded) under
private_data/questionnaire/W02/ (not committed: the code -> path key must stay hidden from raters),
plus a committed sheet of questions, a blank CSV template and the statistics script
(probes/questionnaire_stats.py).  Only the SHA-256 of the key file is committed.
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

from m2a_b import media

B = Path(__file__).resolve().parents[1]
ROOT = B.parent
MED = B / "media/W02"
OUT = B / "records/R066"
Q_PRIVATE = ROOT / "private_data/questionnaire/W02"
PATHS = {"111": "first（不评审）", "211": "第二阶段报告主路径（J2+J1 DP，划分 A）",
         "321": "DINOv2 有序局部匹配逐段挑选（J3+J1 DP 划分 B 同此）", "331": "J3+J1 DP（划分 A，J3 加密复评后）"}


def clip(cid):
    return MED / f"W02_lovehina_split_seg{cid[1]}_c{cid[3]}__a1.mp4"


def seam_stats(out, seams_s):
    prof = media.audio_profile(out)
    rows = []
    for t in seams_s:
        before, after = media.level_at(prof, t - 0.25, t), media.level_at(prof, t, t + 0.25)
        rows.append({"t": round(t, 4), "audio_db_before": before, "audio_db_after": after,
                     "audio_jump_db": None if before is None or after is None else round(after - before, 2)})
    return {"audio_active_ratio": prof["active_ratio"] if prof else None,
            "longest_quiet_s": prof["longest_quiet_s"] if prof else None, "seams": rows}


def main():
    (MED / "compare").mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for code, why in PATHS.items():
        ids = [f"s{p}c{k}" for p, k in zip((1, 2, 3), code)]
        out = MED / "compare" / f"path_{code}__{'_'.join(ids)}.mp4"
        r = media.splice([clip(c) for c in ids], out)
        res[code] = {"why": why, "clips": ids, "file": str(out.relative_to(B)), "sha256": media.sha256(out),
                     "frames": media.probe(out)["n_frames"], "seam_frames": r["seam_frames"], "verify": r["verify"],
                     **seam_stats(out, r["seams_s"])}
        print(code, res[code]["frames"], res[code]["verify"].get("ok"), [s["audio_jump_db"] for s in res[code]["seams"]], flush=True)
    # questionnaire pack
    rng = random.Random(20261215)
    codes = rng.sample(["Q1", "Q2", "Q3", "Q4"], 4)
    order = list(PATHS)
    rng.shuffle(order)
    key = {}
    Q_PRIVATE.mkdir(parents=True, exist_ok=True)
    for qc, path_code in zip(codes, order):
        dst = Q_PRIVATE / f"{qc}.mp4"
        shutil.copy2(B / res[path_code]["file"], dst)
        key[qc] = {"path": path_code, "sha256": media.sha256(dst)}
    kf = Q_PRIVATE / "KEY_do_not_share.json"
    kf.write_text(json.dumps({"seed": 20261215, "key": key}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    res_q = {"videos": sorted(codes), "key_file_sha256": media.sha256(kf), "key_file": str(kf.relative_to(ROOT)),
             "note": "key kept out of the repository; reveal after the ratings are collected"}
    (OUT / "compare.json").write_text(json.dumps({"paths": res, "questionnaire": res_q}, ensure_ascii=False, indent=1) + "\n",
                                      encoding="utf-8")


if __name__ == "__main__":
    main()
