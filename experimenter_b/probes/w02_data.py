"""Love Hina (W02) view of probes/pools.py, kept for the R06.x scripts.  All logic lives in pools.py.

Reviewer combinations on Love Hina: J2+J1 (R04 samples), J3+S2 (R05b), J3+J1, J2+S2.
"""

from __future__ import annotations

from probes.pools import B, FACTS, LAM, SPLITS, Pool, code  # noqa: F401

_P = Pool("lovehina")
STORY = _P.facts
REVIEWERS = ("J2+J1", "J3+S2", "J3+J1", "J2+S2")
POSITIONS = _P.positions
PRICES = _P.prices
WHOLE_PRICE = _P.whole_price
required = _P.required
held_values = Pool.held_values
uadp_units = Pool.uadp_units


def load(reviewer="J2+J1", include_whole=False):
    return _P.load(reviewer, include_whole)


def verdicts(units, ids, use_escalation=True):
    return _P.verdicts(units, ids, use_escalation)


def graph(units, ids, positions=POSITIONS, use_escalation=True):
    return _P.graph(units, ids, use_escalation)


def pool_json(g, vd, pool_id, note):
    return _P.pool_json(g, vd, pool_id, note)
