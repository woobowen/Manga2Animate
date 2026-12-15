"""R06.3 analysis: J4 reliability vs J2 / J3 at equal sample count, local re-review verdicts, and LLM
detection of the constructed controls (hit rate, false alarms, time hits).  No API calls.

Pre-registered definitions (fixed before reading the R063 results):
  flag (absolute)  a review flags a clip if it has a FAIL on a required fact, or any item < 1, or
                   (J4) at least one listed defect
  paired drop      q(control) < q(orig twin) under the same prompt and sample id
  time hit         some FAIL fact / item < 1 / defect cites a time inside the edited window +- 0.5 s
  L1 hit           verdict DEFECT on a window that overlaps the edited window (+- 0.25 s)
Benign and orig controls measure false alarms: their paired-drop rate is the noise floor.
"""

from __future__ import annotations

import json
import re
import statistics as st
from pathlib import Path

from m2a_b import scoring as SC
from probes import w02_data as W

B = W.B
R063 = B / "records/R063"
OUT = R063
DEFECT_WORDS = re.compile(r"金属|第二把|两把|多出|多了|色块|标记|三角|斑|异物|凭空")


def load(name):
    p = R063 / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def q_of(summary):
    v = SC.exact_value(summary) if summary else None
    return None if v is None else float(v)


def reliability_equal_n():
    """Within-slot reliability with the same 3 samples per unit for J2 (s1-s3), J3 (t1-t3 -> s1-s3), J4 (u1-u3)."""
    out = {}
    j4 = load("j4_rows.json")
    srcs = {"J2": (W.load("J2+J1"), ["s1", "s2", "s3"]), "J3": (W.load("J3+J1"), ["s1", "s2", "s3"])}
    for name, (units, ids) in srcs.items():
        groups = {}
        for c in [c for col in W.POSITIONS for c in col]:
            vals = [units[c].get(s).value for s in ids if units[c].get(s).value is not None]
            groups.setdefault(c[:2], []).append(vals)
        out[name] = SC.variance_components(groups, n_per_unit=3)
    if j4:
        groups = {}
        per = {}
        for r in j4["rows"]:
            per.setdefault(r["unit"], []).append(q_of(r["summary"]))
        for c, vals in per.items():
            groups.setdefault(c[:2], []).append([v for v in vals if v is not None])
        out["J4"] = SC.variance_components(groups, n_per_unit=3)
        out["J4_means"] = {c: round(st.mean([v for v in vals if v is not None]), 4) for c, vals in sorted(per.items())}
    return out


def j4_defects():
    j4 = load("j4_rows.json")
    if not j4:
        return None
    out = {}
    for r in j4["rows"]:
        d = out.setdefault(r["unit"], {"samples": 0, "defect_lists": 0, "defect_items": [], "mentions_known_s1c2_issue": 0,
                                       "observe_anomalies": 0, "facts_fail": 0})
        d["samples"] += 1
        defs = r.get("defects") or []
        d["defect_lists"] += bool(defs)
        d["defect_items"] += [f"{x['t0']}-{x['t1']}s {x['region']}: {x['evidence'][:60]}" for x in defs]
        d["observe_anomalies"] += len((r.get("observation") or {}).get("anomalies", []))
        txt = json.dumps(defs, ensure_ascii=False) + json.dumps(r.get("observation"), ensure_ascii=False)
        d["mentions_known_s1c2_issue"] += bool(DEFECT_WORDS.search(txt))
        d["facts_fail"] += bool(r["summary"] and r["summary"]["fact_fail"])
    return out


def local_summary():
    lr = load("local_rows.json")
    if not lr:
        return None
    out = {}
    for r in lr["rows"]:
        k = (r["unit"], r["window_t"])
        out.setdefault(k, []).append((r["summary"] or {}).get("verdict", "INVALID"))
    res = {}
    for (u, t), vs in sorted(out.items()):
        res.setdefault(u, []).append({"t": t, "verdicts": vs, "majority_defect": sum(v == "DEFECT" for v in vs) * 2 > len(vs)})
    evid = {}
    for r in lr["rows"]:
        if (r["summary"] or {}).get("verdict") == "DEFECT":
            evid.setdefault(r["unit"], []).append(f"{r['window_t']}s: {r['summary']['evidence'][:80]}")
    return {"windows": res, "defect_evidence": evid}


def cited_times(summary, defects=None):
    ts = []
    if summary:
        for f in summary["facts"].values():
            if f["status"] == "FAIL":
                ts += f["evidence"]
    for d in defects or []:
        ts += [x for x in (d["t0"], d["t1"]) if x is not None]
    return ts


def item_flag(summary):
    if not summary:
        return None
    vals = summary["items"]["values"].values()
    return summary["fact_fail"] or any(v < 1 for v in vals)


def controls():
    cr = load("controls_rows.json")
    if not cr:
        return None
    man = {m["id"]: m for m in json.loads((B / "records/R064/controls.json").read_text(encoding="utf-8"))["controls"]}
    res = {}
    for prompt in ("J3", "J4"):
        rows = {r["unit"]: r for r in cr[prompt]}
        per = {}
        for cid, r in rows.items():
            m = man[cid]
            orig = rows.get(f"{m['source']}__orig")
            q, qo = q_of(r["summary"]), q_of(orig["summary"]) if orig else None
            defects = r.get("defects") if prompt == "J4" else None
            flag = item_flag(r["summary"])
            if prompt == "J4" and defects:
                flag = True
            w = m["window"]
            hit = None
            if w and m["kind"] in ("local_glitch", "freeze", "missing_action"):
                ts = cited_times(r["summary"], defects)
                hit = any(w[0] - 0.5 <= t <= w[1] + 0.5 for t in ts)
            per.setdefault(m["kind"], []).append({"flag": flag, "paired_drop": None if q is None or qo is None or m["kind"] == "orig" else q < qo,
                                                  "fact_fail": bool(r["summary"] and r["summary"]["fact_fail"]), "time_hit": hit,
                                                  "valid": r["summary"] is not None})
        summ = {}
        for k, xs in per.items():
            v = [x for x in xs if x["valid"]]
            summ[k] = {"n": len(xs), "valid": len(v), "flag_rate": round(st.mean(x["flag"] for x in v), 3) if v else None,
                       "fact_fail_rate": round(st.mean(x["fact_fail"] for x in v), 3) if v else None,
                       "paired_drop_rate": round(st.mean(x["paired_drop"] for x in v if x["paired_drop"] is not None), 3)
                       if any(x["paired_drop"] is not None for x in v) else None,
                       "time_hit_rate": round(st.mean(x["time_hit"] for x in v if x["time_hit"] is not None), 3)
                       if any(x["time_hit"] is not None for x in v) else None}
        res[prompt] = summ
    cl = load("controls_local_rows.json")
    if cl:
        per = {}
        for r in cl["rows"]:
            m = man[r["unit"]]
            w = m["window"]
            overlap = bool(w) and (w[0] - 0.25 <= r["window_t"] <= w[1] + 0.25)
            per.setdefault(m["kind"], []).append({"defect": (r["summary"] or {}).get("verdict") == "DEFECT", "window_on_edit": overlap,
                                                  "verdict": (r["summary"] or {}).get("verdict")})
        res["L1"] = {k: {"n": len(v), "defect_rate": round(st.mean(x["defect"] for x in v), 3),
                         "window_on_edit_rate": round(st.mean(x["window_on_edit"] for x in v), 3) if k == "local_glitch" else None,
                         "hit_rate": round(st.mean(x["defect"] and x["window_on_edit"] for x in v), 3) if k == "local_glitch" else None,
                         "verdicts": [x["verdict"] for x in v]} for k, v in per.items()}
    return res


def spec_summary(name="spec_rows.json"):
    d = load(name)
    if not d:
        return None
    per = {}
    for r in d["rows"]:
        x = per.setdefault(r["unit"], {"samples": 0, "valid": 0, "contradict": 0, "quotes": []})
        x["samples"] += 1
        if r["summary"] is not None:
            x["valid"] += 1
            if r["summary"]["contradict"]:
                x["contradict"] += 1
                x["quotes"] += [f"{i['spec'][:40]} <- {i['quote'][:50]}" for i in r["summary"]["contradict"]]
    for x in per.values():
        x["flag_majority"] = x["contradict"] * 2 > x["samples"]
    return per


def spec_rule():
    """Deterministic spec check (m2a_b/specs.py) on the frames-only J4 observations: originals and controls.
    Post-hoc on the development story (designed after seeing s1c2); reported separately."""
    from m2a_b import specs as SPC
    from probes.r063_review import script_specs

    def scan(rows):
        per = {}
        for r in rows:
            t = json.loads((B / "records/judge_cache" / f"{r['observe']['key']}.json").read_text(encoding="utf-8")).get("raw_text", "")
            c = SPC.conflicts(SPC.parse_specs(script_specs(r["seg"])), t)
            x = per.setdefault(r["unit"], {"samples": 0, "conflict": 0, "quotes": []})
            x["samples"] += 1
            x["conflict"] += bool(c)
            x["quotes"] += [q["quote"] for q in c]
        for x in per.values():
            x["flag_majority"] = x["conflict"] * 2 > x["samples"]
        return per
    out = {"originals": scan(load("j4_rows.json")["rows"])} if load("j4_rows.json") else {}
    cr = load("controls_rows.json")
    if cr:
        out["controls"] = scan(cr["J4"])
    return out


def calls_used():
    """Real (uncached) calls of this phase from the append-only call log, by tag prefix and prompt."""
    out = {}
    for line in (B / "records/review_calls.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        tag = r.get("tag", "")
        if not tag.startswith(("R061", "R063")):
            continue
        k = tag.split("/")[0] + ":" + (r.get("prompt_variant") or "?")
        x = out.setdefault(k, {"calls": 0, "tokens": 0, "parse_fail": 0})
        x["calls"] += 1
        x["tokens"] += (r.get("usage") or {}).get("total_tokens", 0)
        x["parse_fail"] += not r.get("parse_ok", True)
    out["total"] = {"calls": sum(v["calls"] for v in out.values()), "tokens": sum(v["tokens"] for v in out.values()),
                    "parse_fail": sum(v["parse_fail"] for v in out.values())}
    return out


def main():
    res = {"reliability_equal_n": reliability_equal_n(), "j4_defects": j4_defects(), "local": local_summary(),
           "spec": spec_summary(), "controls_spec": spec_summary("controls_spec_rows.json"), "spec_rule": spec_rule(),
           "controls": controls(), "usage": calls_used()}
    (OUT / "analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
