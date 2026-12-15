"""R07: review a story's candidate pool with the frozen protocol (school API; cached; resumable).

  python -m probes.r07_score --story kick --steps lazy full whole      (needs records/R07/<story>/vision.json)

Order is part of the protocol:
  lazy   the main selector (VRLV, m2a_b/lazyverify.py) runs FIRST, live: it reviews only the units it asks
         for (J3 on candidates, J1-seam on seams, samples s1-s3, P2 frames; escalation P3 + e1/e2 when a
         required fact is unresolved).  Its real calls, tokens, rounds and wall time are recorded in
         records/R07/<story>/lazy_live.json.  Nothing else has been reviewed at that point.
  full   the evidence the comparison methods need: J3 and J2 on every candidate (s1-s5), J1-seam on every
         seam (s1-s5), escalation for units unresolved under either fixed split.  Calls already made by
         `lazy` are cache hits (same tags), so they are not paid twice; replayed volumes are never reported
         as paid.
  whole  the two whole clips: J3 and J2 on the three segment windows (cut at the DINOv2 panel alignment,
         records/R07/<story>/vision.json), J1-seam on the two internal seams, s1-s5.
Rows: records/R07/<story>/unit_samples.json (format of probes/r04_score_pool.summarize + `variant`).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from m2a_b import judge, lazyverify as LV, media, scoring as SC
from probes.pools import ROOT, SPLITS, Pool

JUDGE = judge.Judge(cache_dir=Path(__file__).resolve().parents[1] / "records/judge_cache",
                    call_log=Path(__file__).resolve().parents[1] / "records/review_calls.jsonl")
PLAN_P3 = media.SamplePlan("P3_4fps_dense12", base_fps=4.0, first_last=True, dense_fps=12.0, key_pad=0.5)
FACTS_VERSION = str(json.loads((Path(__file__).resolve().parents[1] / "plans/story_facts.json").read_text(encoding="utf-8"))["version"])
WORKERS = 3                     # ECNU ecnu-max: at most 3 concurrent requests per key


class Story:
    def __init__(self, story):
        self.P = Pool(story)
        self.story = story
        self.work = ROOT / "private_data/review/R07" / story
        self.rows_path = self.P.dir / "unit_samples.json"
        self.rows = json.loads(self.rows_path.read_text(encoding="utf-8"))["rows"] if self.rows_path.exists() else []
        self.vision = json.loads((self.P.dir / "vision.json").read_text(encoding="utf-8"))
        self._an, self._frames = {}, {}

    # ------------------------------------------------------------ frames (as r04_score_pool)
    def analyse(self, path, window=None):
        key = (str(path), tuple(window) if window else None)
        if key not in self._an:
            info = media.probe(path)
            prof = media.motion_profile(path)
            cuts = media.detect_cuts(prof, info["fps"])
            t0, t1 = window or (0.0, info["n_frames"] / info["fps"])
            inner = [c["t"] for c in cuts if t0 + 0.1 < c["t"] < t1 - 0.1]
            cut_frames = {c["frame"] for c in cuts}
            peaks = []
            for dval, idx in sorted(((d, k) for k, d in enumerate(prof["d"])), reverse=True):
                t = (idx + 1) / info["fps"]
                if t0 + 0.1 <= t <= t1 - 0.1 and all(abs(idx + 1 - cf) > 2 for cf in cut_frames) \
                        and all(abs(t - x) >= 0.5 for x in inner + peaks):
                    peaks.append(round(t, 4))
                if len(peaks) >= 2:
                    break
            self._an[key] = {"info": info, "cuts": cuts, "keys": sorted(inner + peaks), "window": (t0, t1)}
        return self._an[key]

    def frames(self, uid, path, plan, window=None):
        k = (uid, plan.name)
        if k not in self._frames:
            an = self.analyse(path, window)
            picks = media.plan_indices(an["info"]["n_frames"], an["info"]["fps"], plan,
                                       key_times=an["keys"] if plan.dense_fps else (), window=an["window"])
            self._frames[k] = media.extract_frames(path, picks, self.work / "frames" / uid / plan.name)
        return self._frames[k]

    def seam_frames(self, uid, path, side, window=None):
        plan = media.PLAN_SEAM_TAIL if side == "tail" else media.PLAN_SEAM_HEAD
        k = (uid, plan.name)
        if k not in self._frames:
            an = self.analyse(path, window)
            picks = media.plan_indices(an["info"]["n_frames"], an["info"]["fps"], plan, window=an["window"])
            self._frames[k] = media.extract_frames(path, picks, self.work / "frames" / uid / plan.name)
        return self._frames[k]

    # ------------------------------------------------------------ jobs
    def seg_job(self, uid, seg, path, sample, variant, plan=media.PLAN_2FPS_DENSE, window=None, step="full"):
        fr = self.frames(uid, path, plan, window)
        msgs = judge.segment_messages(f"{self.story}-{uid}", self.P.facts["segments"][seg - 1], self.P.manga(),
                                      self.P.seg_image(seg), fr, variant=variant)
        label = "P2" if plan is media.PLAN_2FPS_DENSE else plan.name        # same plan labels as R04 rows
        return {"messages": msgs, "tag": f"R07/{self.story}/seg/{uid}/{label}/{variant}/{sample}", "variant": variant,
                "sample": sample, "meta": {"unit": uid, "kind": "segment", "segment": seg, "plan": label, "sample": sample,
                                           "step": step, "frame_times": [f["t"] for f in fr]}}

    def seam_job(self, sid, s_from, path_a, path_b, sample, win_a=None, win_b=None, uid_a=None, uid_b=None, step="full"):
        a, b = sid.split("->")
        tail = self.seam_frames(uid_a or a, path_a, "tail", win_a)
        head = self.seam_frames(uid_b or b, path_b, "head", win_b)
        seam = self.P.facts["seams"][s_from - 1]
        msgs = judge.seam_messages(f"{self.story}-{sid}", seam, self.P.manga(),
                                   [self.P.seg_image(s_from), self.P.seg_image(s_from + 1)], tail, head)
        return {"messages": msgs, "tag": f"R07/{self.story}/seam/{sid}/J1/{sample}", "variant": "J1", "sample": sample,
                "meta": {"unit": sid, "kind": "seam", "from_seg": s_from, "sample": sample, "step": step,
                         "frame_times": [f["t"] for f in tail] + [f["t"] for f in head]}}

    def run(self, jobs):
        def one(j):
            rec = JUDGE.ask(j["messages"], j["tag"], j["meta"], prompt_variant=j["variant"], sample_id=j["sample"],
                            facts_version=FACTS_VERSION)
            return self.summarize(j, rec)
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            rows = list(ex.map(one, jobs))
        keys = {r["key"] for r in rows}
        self.rows = [r for r in self.rows if r["key"] not in keys] + rows
        self.save()
        return rows

    def summarize(self, job, rec):
        m = job["meta"]
        if m["kind"] == "segment":
            s = judge.summarize_segment(rec["parsed"], self.P.required(m["unit"]), m["frame_times"]) if "parsed" in rec else None
        else:
            s = judge.summarize_seam(rec["parsed"], m["frame_times"]) if "parsed" in rec else None
        return {"unit": m["unit"], "kind": m["kind"], "plan": m.get("plan", "seam"), "sample": m["sample"],
                "variant": job["variant"], "step": m["step"], "key": rec["key"], "tag": job["tag"], "cached": rec["cached"],
                "elapsed_s": rec["elapsed_s"], "usage": rec.get("usage"), "returned_model": rec.get("returned_model"),
                "parse_error": rec.get("error"), "summary": s}

    def save(self):
        self.P.dir.mkdir(parents=True, exist_ok=True)
        self.rows_path.write_text(json.dumps({"story": self.story, "facts_version": FACTS_VERSION, "rows": self.rows},
                                             ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # ------------------------------------------------------------ escalation
    def escalate(self, uids, variant, step):
        cands = self.P.candidates()
        jobs = [self.seg_job(u, cands[u]["seg"], cands[u]["file"], f"e{i}", variant, PLAN_P3, step=step) for u in uids for i in (1, 2)]
        return self.run(jobs) if jobs else []

    def units(self, variant_seg, variant_seam="J1"):
        mine = [r for r in self.rows if r["unit"].startswith("s") and
                ((r["kind"] == "segment" and r["variant"] == variant_seg) or (r["kind"] == "seam" and r["variant"] == variant_seam))]
        return SC.units_from_rows(mine, skip_prefix=())

    # ------------------------------------------------------------ steps
    def step_lazy(self):
        assert not any(r["step"] != "lazy" for r in self.rows), "lazy must run before any other review of this story"
        cands = self.P.candidates()
        score = {c: self.vision["candidates"][c]["V"] for c in cands}
        pre = {c for c in cands if self.vision["candidates"][c]["prefilter_excluded"]}
        ids = ["s1", "s2", "s3"]
        log = {"t_start": time.time(), "waves": []}

        def verify(units):
            t0 = time.time()
            jobs = []
            for u in units:
                if "->" in u:
                    a, b = u.split("->")
                    jobs += [self.seam_job(u, int(a[1]), cands[a]["file"], cands[b]["file"], s, step="lazy") for s in ids]
                else:
                    jobs += [self.seg_job(u, cands[u]["seg"], cands[u]["file"], s, "J3", step="lazy") for s in ids]
            rows = self.run(jobs)
            units_rec = self.units("J3")
            res, esc = {}, []
            for u in units:
                v = SC.verdict(units_rec[u], ids, self.P.required(u), use_escalation=False)
                if "->" not in u and any(f["status"] == "UNRESOLVED" for f in v.facts.values()):
                    esc.append(u)
            if esc:
                rows += self.escalate(esc, "J3", "lazy")
                units_rec = self.units("J3")
            for u in units:
                v = SC.verdict(units_rec[u], ids, self.P.required(u))
                gate = SC.E_MIN if "->" in u else SC.Q_MIN
                if v.pending or v.value is None:
                    res[u] = LV.PENDING
                elif v.fact_fail or v.value < gate:
                    res[u] = LV.FAIL
                else:
                    res[u] = LV.PASS
            log["waves"].append({"units": units, "verdicts": res, "escalated": esc, "calls": sum(not r["cached"] for r in rows),
                                 "cache_hits": sum(r["cached"] for r in rows),
                                 "tokens": sum((r["usage"] or {}).get("total_tokens", 0) for r in rows if not r["cached"]),
                                 "wall_s": round(time.time() - t0, 1)})
            print("  wave", units, res, flush=True)
            return res
        out = LV.lazy_verify(self.P.positions, score, verify, prefilter_blocked=pre)
        log.update(status=out.status, path=out.path, order=out.order, rounds=out.rounds, verdicts=out.verdicts,
                   prefilter_blocked=sorted(pre), unverified_on_path=out.unverified_on_path,
                   calls=sum(w["calls"] for w in log["waves"]), tokens=sum(w["tokens"] for w in log["waves"]),
                   wall_s=round(time.time() - log["t_start"], 1))
        (self.P.dir / "lazy_live.json").write_text(json.dumps(log, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("lazy:", out.status, out.path, log["calls"], "calls", log["wall_s"], "s", flush=True)

    def step_full(self):
        cands = self.P.candidates()
        S = [f"s{i}" for i in range(1, 6)]
        jobs = [self.seg_job(c, v["seg"], v["file"], s, var) for var in ("J3", "J2") for c, v in sorted(cands.items()) for s in S]
        for p in range(1, self.P.n):
            for a in self.P.positions[p - 1]:
                for b in self.P.positions[p]:
                    if a in cands and b in cands:
                        jobs += [self.seam_job(f"{a}->{b}", p, cands[a]["file"], cands[b]["file"], s) for s in S]
        print("full:", len(jobs), "jobs", flush=True)
        self.run(jobs)
        for var in ("J3", "J2"):
            units = self.units(var)
            todo = set()
            for name, (sel, _) in SPLITS.items():
                for c in cands:
                    v = SC.verdict(units[c], sel, self.P.required(c), use_escalation=False)
                    if any(f["status"] == "UNRESOLVED" for f in v.facts.values()):
                        todo.add(c)
            if todo:
                print("escalate", var, sorted(todo), flush=True)
                self.escalate(sorted(todo), var, "full")

    def step_whole(self):
        S = [f"s{i}" for i in range(1, 6)]
        jobs = []
        for w, path in sorted(self.P.wholes().items()):
            wins = self.vision["whole"][w]["segment_windows"]
            for seg in range(1, self.P.n + 1):
                jobs += [self.seg_job(f"{w}w{seg}", seg, path, s, var, window=tuple(wins[seg - 1]), step="whole")
                         for var in ("J3", "J2") for s in S]
            for seg in range(1, self.P.n):
                jobs += [self.seam_job(f"{w}w{seg}->{w}w{seg + 1}", seg, path, path, s, tuple(wins[seg - 1]), tuple(wins[seg]),
                                       f"{w}w{seg}", f"{w}w{seg + 1}", step="whole") for s in S]
        print("whole:", len(jobs), "jobs", flush=True)
        self.run(jobs)


def step_whole_lovehina_j3(st):
    """Development story only: J3 on the D01 whole-clip windows, with exactly the R04 windows and frames
    (cut-based), so that whole vs split can be compared under the main reviewer on all three stories."""
    from probes import r04_score_pool as P04
    jobs = []
    for vid, path in P04.WHOLE.items():
        info = media.probe(path)
        cuts = media.detect_cuts(media.motion_profile(path), info["fps"])
        b = [0.0, cuts[1]["t"], cuts[3]["t"], info["n_frames"] / info["fps"]]
        for seg in (1, 2, 3):
            uid = f"{vid}w{seg}"
            fr = P04.unit_frames(uid, path, P04.analyse(path, (b[seg - 1], b[seg])), media.PLAN_2FPS_DENSE)
            msgs = judge.segment_messages(f"lovehina-{uid}", st.P.facts["segments"][seg - 1], st.P.manga(), st.P.seg_image(seg), fr, variant="J3")
            jobs += [{"messages": msgs, "tag": f"R07/lovehina/seg/{uid}/P2/J3/s{i}", "variant": "J3", "sample": f"s{i}",
                      "meta": {"unit": uid, "kind": "segment", "segment": seg, "plan": "P2", "sample": f"s{i}", "step": "whole",
                               "frame_times": [f["t"] for f in fr]}} for i in range(1, 6)]
    print("lovehina whole J3:", len(jobs), "jobs", flush=True)
    st.run(jobs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--story", required=True)
    ap.add_argument("--steps", nargs="+", default=["lazy", "full", "whole"], help="lazy full whole | whole_lovehina_j3")
    ap.add_argument("--dry-run", action="store_true", help="build frames and messages, count jobs, no API calls")
    args = ap.parse_args()
    st = Story(args.story)
    if args.dry_run:
        st.run = lambda jobs: print("  would run", len(jobs), "jobs; first tag", jobs[0]["tag"] if jobs else None) or []
    for step in args.steps:
        step_whole_lovehina_j3(st) if step == "whole_lovehina_j3" else getattr(st, f"step_{step}")()


if __name__ == "__main__":
    main()
