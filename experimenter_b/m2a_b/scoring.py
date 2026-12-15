"""Single source of truth for review scores, qualification and path ranking (R06.1).

Every selection entry point (selector B1, review-budget strategies B2, regeneration
replay B3, vision / hybrid rankers) goes through this module, so they share:

1. Exact scores.  A review item is 1, 0.5 or 0, so one sample's q (or e) is the mean
   of its numeric items: a rational number.  Aggregation and path comparison use
   fractions.Fraction; floats appear only for display.  No rounding before comparing.
2. One tie rule.  Larger J wins; exactly equal J -> the smallest tuple of
   within-position indices (pool order = generation order).  Near ties are reported
   separately (how many paths lie within delta of the best).
3. One qualification graph.  A candidate is usable only if its required facts have
   no strict-majority FAIL, nothing is pending (UNRESOLVED fact, too few valid samples),
   and q >= q_min; a seam only if it has enough valid samples and e >= e_min.
   Pending items are routed to review (待核); they are neither passed nor counted as
   confirmed errors, and never by themselves a reason to pay for regeneration.
4. Missing samples stay missing.  A fixed sample id that has no record, a parse error
   or no numeric item is never read as 0, never as a full vote, and later sample ids
   are never pulled forward to fill the gap.  Calls that failed still cost tokens.
"""

from __future__ import annotations

import itertools
import statistics as st
from dataclasses import dataclass, field
from fractions import Fraction

from .judge import majority

Q_MIN = Fraction(1, 2)
E_MIN = Fraction(1, 2)


# ---------------------------------------------------------------- samples

@dataclass
class Sample:
    sid: str
    value: Fraction | None            # exact q (node) or e (edge); None = no valid score
    facts: dict = field(default_factory=dict)   # fact id -> status (nodes)
    tokens: int = 0
    seconds: float = 0.0
    status: str = "ok"                # ok | no_score | parse_error | absent
    reason: str = ""
    requested: bool = True            # False only for 'absent' (no request on record)


def exact_value(summary) -> Fraction | None:
    """Exact mean of the numeric review items of one sample (UNKNOWN / NA left out)."""
    if not summary:
        return None
    vals = [v for v in (summary.get("items") or {}).get("values", {}).values() if isinstance(v, (int, float))]
    if not vals:
        return None
    return sum(Fraction(v).limit_denominator(4) for v in vals) / len(vals)


def sample_from_row(row) -> Sample:
    s = row.get("summary")
    usage = row.get("usage") or {}
    tokens = usage.get("total_tokens", 0) or 0
    if s is None:
        return Sample(row["sample"], None, {}, tokens, row.get("elapsed_s") or 0.0, "parse_error",
                      str(row.get("parse_error") or "no summary"))
    val = exact_value(s)
    facts = {k: v.get("status") for k, v in (s.get("facts") or {}).items()}
    return Sample(row["sample"], val, facts, tokens, row.get("elapsed_s") or 0.0,
                  "ok" if val is not None else "no_score", "" if val is not None else "no numeric item")


@dataclass
class UnitRecord:
    uid: str
    kind: str                          # node | edge
    samples: dict = field(default_factory=dict)      # sid -> Sample (main protocol)
    escalation: dict = field(default_factory=dict)   # sid -> Sample (denser frames, facts only)

    def get(self, sid) -> Sample:
        return self.samples.get(sid) or Sample(sid, None, {}, 0, 0.0, "absent", "no record", requested=False)


def units_from_rows(rows, rename=None, main_plans=("P2", "seam"), escalation_plans=("P3_4fps_dense12",),
                    skip_prefix=("D01",)) -> dict:
    """rows of unit_samples.json / prompt_reliability.json -> {uid: UnitRecord}."""
    out = {}
    for r in rows:
        if r["unit"].startswith(skip_prefix):
            continue
        kind = "node" if r["kind"] == "segment" else "edge"
        u = out.setdefault(r["unit"], UnitRecord(r["unit"], kind))
        smp = sample_from_row(r)
        if rename:
            smp.sid = rename(smp.sid)
        if r["plan"] in escalation_plans:
            u.escalation[smp.sid] = smp
        elif r["plan"] in main_plans:
            u.samples[smp.sid] = smp
    return out


# ---------------------------------------------------------------- unit verdicts

@dataclass
class Verdict:
    uid: str
    kind: str
    value: Fraction | None
    n_requested: int
    n_valid: int
    fact_fail: bool = False
    pending: bool = False
    facts: dict = field(default_factory=dict)        # fact id -> {"votes": [...], "status": ...}
    escalated: bool = False
    calls: int = 0                     # requests actually made (incl. failed ones)
    tokens: int = 0
    reasons: list = field(default_factory=list)

    @property
    def fval(self):
        return None if self.value is None else float(self.value)


def _mean(vals):
    return sum(vals, Fraction(0)) / len(vals) if vals else None


def verdict(unit: UnitRecord, ids, required=(), escalation_ids=("e1", "e2"), use_escalation=True) -> Verdict:
    """Aggregate the fixed sample ids `ids` of one unit (order irrelevant, no substitution)."""
    smp = [unit.get(s) for s in ids]
    valid = [s.value for s in smp if s.value is not None]
    v = Verdict(unit.uid, unit.kind, _mean(valid), len(smp), len(valid),
                calls=sum(s.requested for s in smp), tokens=sum(s.tokens for s in smp))
    for s in smp:
        if s.status != "ok":
            v.reasons.append(f"{s.sid}:{s.status}")
    if not valid or 2 * len(valid) <= len(smp):
        v.pending = True
        v.reasons.append("too few valid samples")
    if unit.kind == "node":
        def vote(samples):
            facts = {}
            for fid in required:
                votes = [s.facts.get(fid, "MISSING") if s.status != "absent" else "MISSING" for s in samples]
                facts[fid] = {"votes": votes, "status": majority(votes)}
            return facts
        facts = vote(smp)
        if use_escalation and any(f["status"] == "UNRESOLVED" for f in facts.values()):
            esc = [unit.escalation[s] for s in escalation_ids if s in unit.escalation]
            if esc:
                facts = vote(smp + esc)
                v.escalated = True
                v.calls += len(esc)
                v.tokens += sum(s.tokens for s in esc)
        v.facts = facts
        v.fact_fail = any(f["status"] == "FAIL" for f in facts.values())
        if any(f["status"] == "UNRESOLVED" for f in facts.values()):
            v.pending = True
            v.reasons.append("required fact unresolved" + (" after escalation" if v.escalated else " (no escalation data)"))
    return v


def verdicts(units: dict, ids_of, required_of=lambda uid: (), **kw) -> dict:
    """ids_of(uid) -> sample ids.  Returns {uid: Verdict}."""
    return {uid: verdict(u, ids_of(uid), required_of(uid) if u.kind == "node" else (), **kw) for uid, u in units.items()}


# ---------------------------------------------------------------- qualification graph

def edge_key(a, b):
    return f"{a}->{b}"


@dataclass
class Graph:
    positions: list                     # list[list[candidate id]] in pool order
    value: dict                         # uid -> Fraction (None allowed for pending)
    node_ok: dict                       # cid -> bool
    edge_ok: dict                       # "a->b" -> bool
    node_state: dict                    # cid -> OK | FACT_FAIL | PENDING | LOW_Q
    edge_state: dict                    # "a->b" -> OK | PENDING | LOW_E
    lam: Fraction = Fraction(1)

    def index_key(self, path):
        return tuple(self.positions[p].index(c) for p, c in enumerate(path))

    def J(self, path, value=None):
        val = value or self.value
        return sum((val[c] for c in path), Fraction(0)) + self.lam * sum(
            (val[edge_key(a, b)] for a, b in zip(path, path[1:])), Fraction(0))

    def S(self, path, value=None):
        n = len(self.positions)
        return float(100 * self.J(path, value) / (n + self.lam * (n - 1)))

    def qualified(self, path):
        return all(self.node_ok[c] for c in path) and all(self.edge_ok[edge_key(a, b)] for a, b in zip(path, path[1:]))

    def real_failures(self, path):
        bad = [c for c in path if self.node_state[c] in ("FACT_FAIL", "LOW_Q")]
        bad += [edge_key(a, b) for a, b in zip(path, path[1:]) if self.edge_state[edge_key(a, b)] == "LOW_E"]
        return bad

    def pending_items(self, path):
        return [c for c in path if self.node_state[c] == "PENDING"] + [
            edge_key(a, b) for a, b in zip(path, path[1:]) if self.edge_state[edge_key(a, b)] == "PENDING"]


def build_graph(positions, vd: dict, lam=1, q_min=Q_MIN, e_min=E_MIN, node_extra_ok=None) -> Graph:
    """vd: {uid: Verdict} for every candidate and every adjacent pair."""
    value, node_ok, edge_ok, ns, es = {}, {}, {}, {}, {}
    for col in positions:
        for c in col:
            v = vd[c]
            value[c] = v.value
            state = "OK"
            if v.fact_fail:
                state = "FACT_FAIL"
            elif v.pending or v.value is None:
                state = "PENDING"
            elif v.value < q_min:
                state = "LOW_Q"
            if state == "OK" and node_extra_ok is not None and not node_extra_ok(c):
                state = "FACT_FAIL"
            ns[c], node_ok[c] = state, state == "OK"
    for p in range(len(positions) - 1):
        for a in positions[p]:
            for b in positions[p + 1]:
                k = edge_key(a, b)
                v = vd[k]
                value[k] = v.value
                state = "PENDING" if (v.pending or v.value is None) else ("LOW_E" if v.value < e_min else "OK")
                es[k], edge_ok[k] = state, state == "OK"
    return Graph([list(c) for c in positions], value, node_ok, edge_ok, ns, es, Fraction(lam))


def rank_paths(g: Graph, qualified_only=True, value=None, missing_as=None):
    """All paths ranked by (-J exact, index tuple).  Pools here are tiny (<= a few hundred paths).
    Paths touching a unit without a value are skipped, unless `missing_as` is given (diagnostic
    ranking of PENDING_REVIEW / NO_QUALIFIED paths only -- never used for a qualified choice)."""
    val = value or g.value
    if missing_as is not None:
        val = {k: (missing_as if v is None else v) for k, v in val.items()}
    out = []
    for p in itertools.product(*g.positions):
        if qualified_only and not g.qualified(p):
            continue
        if any(val.get(u) is None for u in list(p) + [edge_key(a, b) for a, b in zip(p, p[1:])]):
            continue
        out.append((g.J(p, val), g.index_key(p), list(p)))
    out.sort(key=lambda t: (-t[0], t[1]))
    return out


def select(g: Graph, value=None, delta=Fraction(0)) -> dict:
    """Best qualified path.  No qualified path -> PENDING_REVIEW (best path whose only problems are
    pending items) or NO_QUALIFIED (diagnostic best path, reported separately, never silently used)."""
    ranked = rank_paths(g, True, value)
    if ranked:
        top = ranked[0][0]
        return {"status": "QUALIFIED", "path": ranked[0][2], "J": top, "n_qualified": len(ranked),
                "exact_ties": sum(1 for r in ranked if r[0] == top),
                "near_ties": sum(1 for r in ranked if top - r[0] <= delta)}
    allp = rank_paths(g, False, value, missing_as=Fraction(0))
    pend = [r for r in allp if not g.real_failures(r[2])]
    if pend:
        return {"status": "PENDING_REVIEW", "path": pend[0][2], "J": pend[0][0], "n_qualified": 0,
                "pending_items": g.pending_items(pend[0][2])}
    return {"status": "NO_QUALIFIED", "path": allp[0][2] if allp else None, "J": allp[0][0] if allp else None,
            "n_qualified": 0, "failures": g.real_failures(allp[0][2]) if allp else None}


def position_agreement(a, b):
    if not a or not b:
        return None
    return sum(x == y for x, y in zip(a, b)) / len(a)


def random_reference(g: Graph, ref_value, qualified_only=True):
    """Uniform draw over the paths a selector could have chosen (same qualification graph),
    scored with reference values: mean, sd, best, worst (S units)."""
    paths = [p for p in itertools.product(*g.positions) if (g.qualified(p) or not qualified_only)]
    ss = [g.S(p, ref_value) for p in paths]
    if not ss:
        return {"n_paths": 0}
    return {"n_paths": len(ss), "mean": st.mean(ss), "sd": st.pstdev(ss), "best": max(ss), "worst": min(ss)}


def to_jsonable(x):
    """json.dumps default= hook: Fractions become floats (display only)."""
    if isinstance(x, Fraction):
        return float(x)
    if isinstance(x, (set, tuple)):
        return list(x)
    if isinstance(x, Verdict):
        return {k: getattr(x, k) for k in ("uid", "kind", "value", "n_requested", "n_valid", "fact_fail", "pending",
                                           "escalated", "calls", "tokens", "reasons")}
    raise TypeError(type(x))


# ---------------------------------------------------------------- reliability

def variance_components(groups_by_slot: dict, n_per_unit=None, ks=(1, 2, 3, 5, 10)) -> dict:
    """One-way random effects, computed two ways.

    groups_by_slot: {slot: [[values of unit 1], [values of unit 2], ...]} where a slot is a story
    position (nodes) or a boundary (edges).  `pooled` treats all units as one population, so
    differences between positions count as 'candidate differences'; `within_slot` removes the
    slot effect (between-candidate variance is computed inside each slot, then averaged).
    Negative between-variance estimates are truncated to 0, which means 'no stable difference
    measurable', not 'all candidates equal'.
    """
    allg = [g for gs in groups_by_slot.values() for g in gs if len(g) >= 2]
    if not allg:
        return {}
    w = st.mean(st.variance([float(x) for x in g]) for g in allg)
    n = n_per_unit or st.mean(len(g) for g in allg)

    def rel(b):
        return {k: (round(b / (b + w / k), 3) if b + w > 0 else None) for k in ks}

    b_pool = max(0.0, st.variance([st.mean(float(x) for x in g) for g in allg]) - w / n)
    slot_b = []
    for gs in groups_by_slot.values():
        gs = [g for g in gs if len(g) >= 2]
        if len(gs) >= 2:
            slot_b.append(st.variance([st.mean(float(x) for x in g) for g in gs]))
    b_slot = max(0.0, st.mean(slot_b) - w / n) if slot_b else 0.0
    return {"units": len(allg), "within_sd": round(w ** 0.5, 4),
            "pooled": {"between_sd": round(b_pool ** 0.5, 4), "reliability_k": rel(b_pool)},
            "within_slot": {"between_sd": round(b_slot ** 0.5, 4), "reliability_k": rel(b_slot)}}
