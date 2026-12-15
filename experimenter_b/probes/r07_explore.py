"""R07 auxiliary exploration (diagnostics only; never changes the main selection).

  python -m probes.r07_explore --story kick [--parts j4 l1 l1b spec]      (vision venv + ECNU_API_KEY)

  j4    J4 observe-then-compare on every candidate, samples u1-u3, P2 frames (same as R06.3)
  l1    original local re-review L1 (R06.3): top-2 windows by weak-patch share, union box, 1 sample
  l1b   revised L1b (frozen before the holdout stories): one window per storyboard panel run, the largest
        connected weak region, question also covers persistent contradictions with the panel, 1 sample
  spec  plans/spec_items.json: deterministic material check (m2a_b/specs.py) and text-only LLM spec check
        on the frames-only J4 observations; segments without applicable items are NOT_APPLICABLE
Writes records/R07/<story>/explore.json.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import cv2

from m2a_b import judge, media, specs as SPC, vision as V
from probes import r063_review as R6
from probes.r07_score import FACTS_VERSION, JUDGE, WORKERS, Story

SPEC_ITEMS = json.loads((V.B / "plans/spec_items.json").read_text(encoding="utf-8"))["items"]


def usage(rec):
    return {"key": rec["key"], "cached": rec["cached"], "elapsed_s": rec["elapsed_s"], "usage": rec.get("usage"),
            "parse_error": rec.get("error")}


def pmap(fn, jobs):
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        return list(ex.map(lambda j: fn(*j), jobs))


class Explore:
    def __init__(self, story):
        self.S = Story(story)
        self.P = self.S.P
        self.story = story
        self.path = self.P.dir / "explore.json"
        self.out = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.cands = self.P.candidates()

    def save(self):
        self.path.write_text(json.dumps(self.out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # ------------------------------------------------------------ J4
    def j4_one(self, uid, sample):
        seg = self.cands[uid]["seg"]
        frames = self.S.frames(uid, self.cands[uid]["file"], media.PLAN_2FPS_DENSE)
        a = JUDGE.ask(judge.observe_messages(frames), f"R07/{self.story}/J4-observe/{uid}/{sample}", {"unit": uid},
                      prompt_variant="J4-observe", sample_id=sample, facts_version=FACTS_VERSION)
        obs = a.get("parsed") or {"note": "observation unavailable (parse error)"}
        msgs = judge.compare_messages(f"{self.story}-{uid}", self.P.facts["segments"][seg - 1], self.P.manga(),
                                      self.P.seg_image(seg), frames, obs)
        b = JUDGE.ask(msgs, f"R07/{self.story}/J4/{uid}/{sample}", {"unit": uid}, prompt_variant="J4", sample_id=sample,
                      facts_version=FACTS_VERSION)
        summ = judge.summarize_segment(b["parsed"], self.P.required(uid), [f["t"] for f in frames]) if "parsed" in b else None
        return {"unit": uid, "seg": seg, "sample": sample, "observe": usage(a), "compare": usage(b),
                "observation_raw": a.get("raw_text", ""), "observation": judge.summarize_observation(a.get("parsed")),
                "summary": summ, "defects": judge.summarize_defects(b.get("parsed")) if "parsed" in b else None}

    def part_j4(self):
        self.out["j4"] = pmap(self.j4_one, [(u, f"u{i}") for u in sorted(self.cands) for i in (1, 2, 3)])
        self.save()

    # ------------------------------------------------------------ L1 / L1b
    def window_frames(self, uid, path, t, box):
        info = media.probe(path)
        fps, n = info["fps"], info["n_frames"]
        ts = sorted({round(x, 4) for x in [t - 0.75] + [t - 0.25 + i * 0.125 for i in range(5)] + [t + 0.75] if 0 <= x <= (n - 1) / fps})
        picks = [{"index": int(round(x * fps)), "t": round(int(round(x * fps)) / fps, 4), "why": "local"} for x in ts]
        d = self.S.work / "frames" / uid / f"w{t:.2f}"
        frames = media.extract_frames(path, picks, d)
        crops = []
        if box:
            h, w = info["height"], info["width"]
            bw, bh = box[2] - box[0], box[3] - box[1]
            x0, y0 = max(0, int(box[0] - 0.25 * bw)), max(0, int(box[1] - 0.25 * bh))
            x1, y1 = min(w, int(box[2] + 0.25 * bw)), min(h, int(box[3] + 0.25 * bh))
            cap = cv2.VideoCapture(str(path))
            for fr in frames[1:-1]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fr["index"])
                ok, img = cap.read()
                if not ok:
                    continue
                cp = img[y0:y1, x0:x1]
                s = 360 / max(cp.shape[:2])
                cp = cv2.resize(cp, (max(1, int(cp.shape[1] * s)), max(1, int(cp.shape[0] * s))))
                f = d / f"crop_{fr['index']:04d}.jpg"
                cv2.imwrite(str(f), cp, [cv2.IMWRITE_JPEG_QUALITY, 90])
                crops.append({"t": fr["t"], "file": str(f)})
            cap.release()
        return frames, crops

    def local_one(self, uid, win, variant):
        seg, path = self.cands[uid]["seg"], self.cands[uid]["file"]
        info = media.probe(path)
        frames, crops = self.window_frames(uid, path, win["t"], win["box"])
        rt = R6.region_text(win["box"], (info["height"], info["width"])) if win["box"] else "整帧"
        w = (max(0.0, win["t"] - 0.25), win["t"] + 0.25)
        msgs = judge.local_messages(f"{self.story}-{uid}", self.P.seg_image(seg), frames, crops, w, rt, variant=variant)
        r = JUDGE.ask(msgs, f"R07/{self.story}/{variant}/{uid}/{win['t']:.2f}/k1", {"unit": uid, "t": win["t"]},
                      prompt_variant=variant, sample_id="k1", facts_version=FACTS_VERSION)
        return {"unit": uid, "variant": variant, "window_t": round(win["t"], 3), "box": win["box"], "call": usage(r),
                "summary": judge.summarize_local(r.get("parsed")) if "parsed" in r else None}

    def part_local(self, variant):
        d = V.Dino("dinov2-small-q", "aspect")
        refs = {seg: [d(p.image) for p in V.storyboard_panels(self.story, seg)] for seg in range(1, self.P.n + 1)}
        jobs, wins = [], {}
        for u in sorted(self.cands):
            seg = self.cands[u]["seg"]
            if variant == "L1":
                wins[u] = R6.pick_windows(R6.weak_series(self.cands[u]["file"], seg, d, refs[seg], "union"))
            else:
                wins[u] = R6.pick_per_panel(R6.weak_series(self.cands[u]["file"], seg, d, refs[seg], "component"))
            jobs += [(u, w, variant) for w in wins[u]]
        self.out[variant.lower()] = {"windows": {u: [{"t": w["t"], "box": w["box"]} for w in ws] for u, ws in wins.items()},
                                     "rows": pmap(self.local_one, jobs)}
        self.save()

    # ------------------------------------------------------------ specs
    def spec_one(self, row):
        items = [i for i in SPEC_ITEMS if i["story"] == self.story and i["segment"] == row["seg"]]
        det = [i for i in items if i["check"] == "deterministic"]
        llm = [i for i in items if i["check"] in ("llm", "deterministic")]
        res = {"unit": row["unit"], "sample": row["sample"], "items": len(items),
               "deterministic": "NOT_APPLICABLE" if not det else None, "llm": "NOT_APPLICABLE" if not llm else None}
        if det:
            c = SPC.conflicts(SPC.parse_specs([i["source"] for i in det]), row["observation_raw"])
            res["deterministic"] = {"conflicts": c, "flag": bool(c)}
        if llm:
            obs = None
            try:
                obs = judge.extract_json(row["observation_raw"])
            except ValueError:
                pass
            if obs is None:
                res["llm"] = "NO_OBSERVATION"
            else:
                sents = [f"[{i['entity']}] {i['source']} (allowed: {i['allowed']})" for i in llm]
                r = JUDGE.ask(judge.spec_messages(sents, {"shots": obs.get("shots", [])}),
                              f"R07/{self.story}/SPEC/{row['unit']}/{row['sample']}", {"unit": row["unit"]},
                              prompt_variant="SPEC", sample_id=row["sample"], facts_version=FACTS_VERSION)
                s = judge.summarize_spec(r.get("parsed")) if "parsed" in r else None
                res["llm"] = {"call": usage(r), "summary": s, "flag": bool(s and s["contradict"])}
        return res

    def part_spec(self):
        rows = self.out.get("j4") or []
        self.out["spec"] = pmap(self.spec_one, [(r,) for r in rows])
        self.save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--story", required=True)
    ap.add_argument("--parts", nargs="+", default=["j4", "l1", "l1b", "spec"])
    args = ap.parse_args()
    ex = Explore(args.story)
    for part in args.parts:
        {"j4": ex.part_j4, "l1": lambda: ex.part_local("L1"), "l1b": lambda: ex.part_local("L1b"), "spec": ex.part_spec}[part]()
        print(part, "done", flush=True)


if __name__ == "__main__":
    main()
