"""R07 media for one story: archived originals, overviews, spliced paths with audio, a manga / storyboard /
candidates / final comparison figure, and the anonymous questionnaire pack (ratings left blank).

  python -m probes.r07_media --story kick       (vision venv; after r07_select)

Outputs
  media/<wave>/                 originals (SHA-256 checked against the run records), whole clips, sheets
  media/<wave>/compare/         path_<code>__<ids>.mp4: one file per distinct selected path (audio kept, verified)
  records/R07/<story>/assets/   comparison.jpg, pool_overview.jpg
  records/R07/<story>/media.json
  private_data/questionnaire/<wave>/Q*.mp4 + KEY_do_not_share.json (not committed; only the key's SHA-256 is)
"""

from __future__ import annotations

import argparse
import json
import random
import shutil

import cv2
import numpy as np

from m2a_b import media, vision as V
from probes.pools import ROOT, Pool, code

METHODS_FOR_VIDEO = ["VRLV (main)", "first", "J3+J1 DP", "J2+J1 DP", "DINO only", "J3+DINO equal"]


def archive(P):
    out = {}
    med = V.B / "media" / P.cfg["wave"]
    med.mkdir(parents=True, exist_ok=True)
    for f in sorted((V.B / "records/runs" / P.cfg["wave"]).glob("*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec.get("execution_status") != "SUCCEEDED":
            continue
        src = ROOT / rec["outputs"][0]
        dst = med / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
        assert media.sha256(dst) == rec["output_hashes"][0], dst
        out[rec["logical_job_id"]] = {"file": str(dst.relative_to(V.B)), "sha256": rec["output_hashes"][0], "cost": rec.get("actual_amount")}
    return out


def frame_at(path, t):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, img = cap.read()
    cap.release()
    return img if ok else np.zeros((720, 1280, 3), np.uint8)


def label(img, text, color=(255, 255, 255)):
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return img


def fit(img, w, h):
    s = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    canvas = np.full((h, w, 3), 255, np.uint8)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    canvas[y:y + r.shape[0], x:x + r.shape[1]] = r
    return canvas


def comparison(P, sel, vision, out_path):
    """Row 0: manga page(s) + storyboard.  Rows 1..N: storyboard panels of the segment, then each candidate at the
    middle of its two aligned panel runs; the main (VRLV) pick framed in green, prefiltered or failed in red."""
    cands = P.candidates()
    main = next(r["path"] for r in sel["methods"]["A"]["rows"] if r["method"] == "VRLV (main)") or ""
    W, H = 256, 144
    rows = []
    top = [fit(cv2.imread(str(m)), 2 * W, 3 * H) for m in P.manga()][:2]
    top.append(fit(cv2.imread(str(ROOT / P.segin["storyboard"]["path"])), 3 * W, 3 * H))
    row0 = np.hstack(top)
    rows.append(row0)
    for p, col in enumerate(P.positions, 1):
        tiles = [label(fit(pn.image, W, H), f"panel {pn.index}") for pn in V.storyboard_panels(P.story, p)]
        for c in col:
            vc = vision["candidates"][c]
            cut = vc["patch"]["cut_t"][0]
            dur = vc["n_frames"] / 4.0
            for t in (cut / 2, (cut + dur) / 2):
                img = label(fit(frame_at(cands[c]["file"], t), W, H), f"{c} {t:.1f}s V={vc['V']:.3f}")
                chosen = len(main) >= p and main[p - 1] == c[-1]
                colr = (0, 200, 0) if chosen else ((0, 0, 255) if vc["prefilter_excluded"] else None)
                if colr:
                    cv2.rectangle(img, (0, 0), (W - 1, H - 1), colr, 4)
                tiles.append(img)
        rows.append(np.hstack(tiles))
    width = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.full((r.shape[0], width - r.shape[1], 3), 255, np.uint8)]) if r.shape[1] < width else r for r in rows]
    cv2.imwrite(str(out_path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def pool_overview(P, out_path, n=6):
    """One row per candidate (segment by segment), n evenly spaced frames, timestamps burnt in."""
    rows = []
    for c, info in sorted(P.candidates().items()):
        cap = cv2.VideoCapture(str(info["file"]))
        N, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 24
        tiles = []
        for i in range(n):
            k = int(round(i * (N - 1) / (n - 1)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, img = cap.read()
            tiles.append(label(fit(img if ok else np.zeros((720, 1280, 3), np.uint8), 256, 144), f"{c} {k / fps:.2f}s"))
        cap.release()
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(out_path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--story", required=True)
    args = ap.parse_args()
    P = Pool(args.story)
    sel = json.loads((P.dir / "select.json").read_text(encoding="utf-8"))
    vision = json.loads((P.dir / "vision.json").read_text(encoding="utf-8"))
    med = V.B / "media" / P.cfg["wave"]
    res = {"archived": archive(P)} if args.story != "lovehina" else {}
    (P.dir / "assets").mkdir(parents=True, exist_ok=True)
    comparison(P, sel, vision, P.dir / "assets/comparison.jpg")
    pool_overview(P, P.dir / "assets/pool_overview.jpg")
    cands = P.candidates()
    paths = {}
    for r in sel["methods"]["A"]["rows"]:
        if r["method"] in METHODS_FOR_VIDEO and r["path"]:
            paths.setdefault(r["path"], []).append(r["method"])
    (med / "compare").mkdir(parents=True, exist_ok=True)
    spliced = {}
    for pc, methods in paths.items():
        ids = [f"s{p}c{k}" for p, k in zip(range(1, P.n + 1), pc)]
        out = med / "compare" / f"path_{pc}__{'_'.join(ids)}.mp4"
        r = media.splice([cands[c]["file"] for c in ids], out)
        aud = media.audio_profile(out)
        jumps = [None if aud is None else round((media.level_at(aud, t, t + 0.25) or -120) - (media.level_at(aud, t - 0.25, t) or -120), 2)
                 for t in r["seams_s"]]
        spliced[pc] = {"methods": methods, "file": str(out.relative_to(V.B)), "sha256": media.sha256(out),
                       "frames": media.probe(out)["n_frames"], "seam_frames": r["seam_frames"], "verify_ok": r["verify"].get("ok"),
                       "seam_audio_jump_db": jumps}
        print(pc, methods, r["verify"].get("ok"), flush=True)
    res["spliced"] = spliced
    b4 = sel.get("b4") or {}
    wholes = P.wholes()
    pick_row = next((r for r in b4.get("rows", []) if r["system"].startswith("whole K=2")), None)
    pick = pick_row["system"].split("picks ")[1].rstrip(")") if pick_row else sorted(wholes)[0]
    res["whole_pick"] = pick
    if args.story == "lovehina":           # the development story's pack exists (records/R066, Q1-Q4)
        res["questionnaire"] = "records/R066/compare.json"
        (P.dir / "media.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return
    # questionnaire: distinct videos -> random codes (seeded per story); key kept out of the repository
    videos = {f"split {pc} ({'/'.join(v['methods'])})": V.B / v["file"] for pc, v in spliced.items()
              if any(m in v["methods"] for m in ("VRLV (main)", "first", "J3+J1 DP", "J2+J1 DP"))}
    videos[f"whole {pick}"] = wholes[pick]
    rng = random.Random(f"R07-{args.story}")
    keys = list(videos)
    rng.shuffle(keys)
    qdir = ROOT / "private_data/questionnaire" / P.cfg["wave"]
    qdir.mkdir(parents=True, exist_ok=True)
    key = {}
    for i, k in enumerate(keys, 1):
        dst = qdir / f"{args.story}_Q{i}.mp4"
        shutil.copy2(videos[k], dst)
        key[f"{args.story}_Q{i}"] = {"source": k, "sha256": media.sha256(dst)}
    kf = qdir / "KEY_do_not_share.json"
    kf.write_text(json.dumps({"story": args.story, "key": key}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    res["questionnaire"] = {"videos": sorted(key), "key_file": str(kf.relative_to(ROOT)), "key_sha256": media.sha256(kf)}
    # blank rating sheet: 12 raters, cyclic Latin-square viewing order
    import csv
    codes = sorted(key, key=lambda k: int(k.split("Q")[1]))
    with open(P.dir / f"问卷评分模板_{args.story}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["rater_id", "video", "order_position", "fidelity", "quality", "coherence", "overall", "rank", "defects_noted"])
        for r in range(12):
            order = codes[r % len(codes):] + codes[:r % len(codes)]
            for pos, v in enumerate(order, 1):
                w.writerow([f"R{r + 1:02d}", v, pos, "", "", "", "", "", ""])
    (P.dir / "media.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
