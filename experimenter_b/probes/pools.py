"""Per-story candidate pools and review samples (R07).  One loader for every analysis and story.

Stories (plans/story_facts.json):
  lovehina  development  split pool W02 (4 + 4 + 7 s), whole clips W01 D01 c1/c2
  kick      holdout      split pool W03 (5 + 5 + 5 s), whole clips W03 whole c1/c2
  elf3      holdout      split pool W04 (5 + 5 + 5 s), whole clips W04 whole c1/c2

Candidate ids: s{position}c{k}; seams 's1c2->s2c1'; whole windows {prefix}c{k}w{segment}.
Review samples (rows in the unit_samples format of probes/r04_score_pool.summarize):
  lovehina  J2 / J1 from records/R04, J3 / S2 from records/R05 (t -> s), J3 escalation from R061
  kick/elf3 records/R07/<story>/unit_samples.json, every row tagged with its prompt `variant`
Fixed splits (pre-registered; 5 samples per unit): A = select s1-s3 / held-out s4-s5,
B = select s3-s5 / held-out s1-s2.  Sensitivity analysis on shared samples, not two experiments.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from m2a_b import pricing, scoring as SC, uadp as U

B = Path(__file__).resolve().parents[1]
ROOT = B.parent
FACTS = json.loads((B / "plans/story_facts.json").read_text(encoding="utf-8"))
SEGIN = json.loads((B / "plans/segment_inputs.json").read_text(encoding="utf-8"))
SPLITS = {"A": (["s1", "s2", "s3"], ["s4", "s5"]), "B": (["s3", "s4", "s5"], ["s1", "s2"])}
LAM = 1
STORIES = {
    "lovehina": {"wave": "W02", "whole_prefix": "D01", "role": "development",
                 "whole_files": {"D01c1": "media/W01/W01_D01_ref_c1__a2.mp4", "D01c2": "media/W01/W01_D01_ref_c2__a1.mp4"}},
    "kick": {"wave": "W03", "whole_prefix": "WH", "role": "holdout", "whole_files": None},
    "elf3": {"wave": "W04", "whole_prefix": "WH", "role": "holdout", "whole_files": None},
}
MODEL_KEY = "seedance-2.0-mini"


def price(seconds):
    return pricing.estimate_cost(MODEL_KEY, "720p", seconds)["cost_cny"]


def code(path):
    """['s1c2','s2c1','s3c1'] -> '211'."""
    return "".join(c[-1] for c in path) if path else "—"


class Pool:
    def __init__(self, story):
        self.story = story
        self.cfg = STORIES[story]
        self.facts = next(s for s in FACTS["stories"] if s["id"] == story)
        self.segin = next(s for s in SEGIN["stories"] if s["story"] == story)
        self.n = len(self.segin["segments"])
        self.positions = [[f"s{p}c{k}" for k in (1, 2, 3)] for p in range(1, self.n + 1)]
        self.durations = [g["duration"] for g in self.segin["segments"]]
        self.prices = [price(d) for d in self.durations]
        self.whole_price = price(sum(self.durations))
        self.dir = B / "records/R07" / story

    # ------------------------------------------------------------ facts and inputs
    def required(self, uid):
        if "->" in uid:
            return []
        seg = int(uid[1]) if uid.startswith("s") else int(uid[-1])
        return [f["id"] for f in self.facts["segments"][seg - 1]["required"]]

    def manga(self):
        d = ROOT / "private_data/m2a_eval" / self.story / "manga"
        return sorted(d.glob("*.jpg")) + sorted(d.glob("*.png"))

    def seg_image(self, seg):
        return ROOT / next(g for g in self.segin["segments"] if g["segment"] == seg)["image"]["path"]

    def candidates(self):
        """Split candidates from run records: {id: {seg, k, file, sha256}} (SUCCEEDED only)."""
        out = {}
        for f in sorted((B / "records/runs" / self.cfg["wave"]).glob("*.json")):
            rec = json.loads(f.read_text(encoding="utf-8"))
            parts = rec["logical_job_id"].split("/")
            if rec.get("execution_status") != "SUCCEEDED" or parts[2] != "split":
                continue
            seg, k = int(parts[3][3:]), int(parts[4][1:])
            out[f"s{seg}c{k}"] = {"seg": seg, "k": k, "file": self.media_file(rec), "sha256": rec["output_hashes"][0]}
        return out

    def wholes(self):
        if self.cfg["whole_files"]:
            return {k: B / v for k, v in self.cfg["whole_files"].items()}
        out = {}
        for f in sorted((B / "records/runs" / self.cfg["wave"]).glob("*.json")):
            rec = json.loads(f.read_text(encoding="utf-8"))
            parts = rec["logical_job_id"].split("/")
            if rec.get("execution_status") == "SUCCEEDED" and parts[2] == "whole":
                out[f"{self.cfg['whole_prefix']}{parts[3]}"] = self.media_file(rec)
        return out

    def media_file(self, rec):
        """Committed copy under media/<wave>/ if present, else the downloaded original."""
        src = ROOT / rec["outputs"][0]
        dst = B / "media" / self.cfg["wave"] / src.name
        return dst if dst.exists() else src

    # ------------------------------------------------------------ review samples
    def _rows(self, path):
        p = B / path
        return json.loads(p.read_text(encoding="utf-8"))["rows"] if p.exists() else []

    def load(self, reviewer="J3+J1", include_whole=False):
        """-> {uid: scoring.UnitRecord} for candidates and seams under one reviewer combination."""
        seg_p, seam_p = reviewer.split("+")
        if self.story == "lovehina":
            return self._load_lovehina(seg_p, seam_p, include_whole)
        rows = self._rows(f"records/R07/{self.story}/unit_samples.json")
        mine = [r for r in rows if (r["kind"] == "segment" and r.get("variant") == seg_p)
                or (r["kind"] == "seam" and r.get("variant") == seam_p)]
        if not include_whole:
            mine = [r for r in mine if r["unit"].startswith("s")]
        return SC.units_from_rows(mine, skip_prefix=())

    def _load_lovehina(self, seg_p, seam_p, include_whole):
        t_to_s = lambda sid: "s" + sid[1:] if sid.startswith("t") else sid
        r04 = self._rows("records/R04/unit_samples.json")
        r05b = self._rows("records/R05/prompt_reliability.json")
        units = {}
        if seg_p == "J2":
            units.update(SC.units_from_rows([r for r in r04 if r["kind"] == "segment"]))
        else:
            esc = self._rows("records/R061/j3_escalation.json")
            units.update(SC.units_from_rows([r for r in r05b if r["kind"] == "segment"] + esc, rename=t_to_s))
        if seam_p == "J1":
            units.update(SC.units_from_rows([r for r in r04 if r["kind"] == "seam"]))
        else:
            units.update(SC.units_from_rows([r for r in r05b if r["kind"] == "seam"], rename=t_to_s))
        if include_whole:      # whole-clip windows: J2 segments and J1 seams (R04); J3 windows from R07 if present
            whole = [r for r in r04 if r["unit"].startswith("D01") and ((r["kind"] == "segment" and seg_p == "J2") or
                                                                         (r["kind"] == "seam" and seam_p == "J1"))]
            if seg_p == "J3":
                whole += [r for r in self._rows("records/R07/lovehina/unit_samples.json")
                          if r["unit"].startswith("D01") and r["kind"] == "segment" and r.get("variant") == "J3"]
            units.update(SC.units_from_rows(whole, skip_prefix=()))
        return units

    # ------------------------------------------------------------ shared rules
    def verdicts(self, units, ids, use_escalation=True):
        return SC.verdicts(units, lambda uid: ids, self.required, use_escalation=use_escalation)

    def graph(self, units, ids, use_escalation=True):
        return SC.build_graph(self.positions, self.verdicts(units, ids, use_escalation), LAM)

    @staticmethod
    def held_values(units, ids):
        """Reference values: plain mean of the valid held-out samples (no qualification, no escalation)."""
        out = {}
        for uid, u in units.items():
            vals = [u.get(s).value for s in ids if u.get(s).value is not None]
            out[uid] = sum(vals, Fraction(0)) / len(vals) if vals else None
        return out

    @staticmethod
    def uadp_units(units, ids):
        """Sample streams in the fixed order `ids`; a requested sample without a valid score stays as None."""
        out = {}
        for uid, u in units.items():
            smp = [u.get(s) for s in ids if u.get(s).requested]
            out[uid] = U.Unit(uid, u.kind, [s.value for s in smp], [s.tokens for s in smp], [s.seconds for s in smp],
                              [s.facts for s in smp], list(u.escalation.values()))
        return out

    def pool_json(self, g, vd, pool_id, note):
        """Selector / replay pool with exact values ("num/den") and pending flags."""
        frac = lambda x: None if x is None else f"{x.numerator}/{x.denominator}"
        pos = []
        for p, col in enumerate(g.positions, 1):
            pos.append({"position": p, "candidates": [
                {"id": c, "q": float(g.value[c]) if g.value[c] is not None else 0.0, "q_exact": frac(g.value[c]),
                 "fact_fail": g.node_state[c] == "FACT_FAIL", "pending": g.node_state[c] == "PENDING",
                 "generation_order": int(c[-1]), "conditioned_on": None,
                 "facts": {f: v["status"] for f, v in vd[c].facts.items()}, "escalated": vd[c].escalated,
                 "n_valid": vd[c].n_valid} for c in col]})
        edges = []
        for k, v in g.edge_state.items():
            a, b = k.split("->")
            edges.append({"from": a, "to": b, "e": float(g.value[k]) if g.value[k] is not None else 0.0,
                          "e_exact": frac(g.value[k]), "pending": v == "PENDING", "n_valid": vd[k].n_valid})
        return {"kind": "REAL_POOL", "pool_id": pool_id, "note": note,
                "objective": {"lambda": LAM, "q_min": 0.5, "e_min": 0.5}, "positions": pos, "edges": edges}
