"""Blind questionnaire statistics (standard library only).  Human scores are collected by the user;
this script never fills or simulates them.

Usage:
  python3 -m probes.questionnaire_stats ratings.csv [--key private_data/questionnaire/W02/KEY_do_not_share.json]

CSV columns (records/R066/问卷评分模板.csv): rater_id, video, order_position, fidelity, quality,
coherence, overall, rank, defects_noted.  Scores are integers 1-5, rank 1 = best among the videos a
rater saw.  Empty cells are missing (never imputed).

Reported: per video mean and 95 % bootstrap interval of each score; Friedman test on ranks
(chi-square approximation) and Kendall's W (agreement between raters); pairwise sign tests on
'overall' with exact binomial p (two-sided) and Holm correction.  With --key, video codes are
mapped back to selection paths only in the printed output.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
import statistics as st

DIMS = ("fidelity", "quality", "coherence", "overall")


def gammq(a, x):
    """Upper regularised gamma Q(a, x) (series / continued fraction)."""
    if x <= 0:
        return 1.0
    if x < a + 1:
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(500):
            ap += 1
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-14:
                break
        return 1.0 - s * math.exp(-x + a * math.log(x) - math.lgamma(a))
    b, c, d = x + 1 - a, 1e300, 1.0 / (x + 1 - a)
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        h *= d * c
        if abs(d * c - 1) < 1e-14:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_sf(x, df):
    return gammq(df / 2, x / 2)


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    pk = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    return min(1.0, sum(p for p in pk if p <= pk[k] + 1e-15))


def load(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not r.get("rater_id") or not r.get("video"):
                continue
            rec = {"rater": r["rater_id"].strip(), "video": r["video"].strip()}
            for k in DIMS + ("rank",):
                v = (r.get(k) or "").strip()
                rec[k] = int(v) if v else None
            rows.append(rec)
    return rows


def friedman(rows):
    by = {}
    for r in rows:
        if r["rank"] is not None:
            by.setdefault(r["rater"], {})[r["video"]] = r["rank"]
    videos = sorted({v for d in by.values() for v in d})
    full = [d for d in by.values() if set(d) == set(videos)]
    n, k = len(full), len(videos)
    if n < 2 or k < 2:
        return {"raters_complete": n, "note": "too few complete rankings"}
    R = {v: sum(d[v] for d in full) for v in videos}
    chi = 12 / (n * k * (k + 1)) * sum(x * x for x in R.values()) - 3 * n * (k + 1)
    W = chi / (n * (k - 1))
    return {"raters_complete": n, "mean_rank": {v: round(R[v] / n, 3) for v in videos}, "chi2": round(chi, 3),
            "df": k - 1, "p": round(chi2_sf(chi, k - 1), 4), "kendall_W": round(W, 3)}


def boot_ci(xs, reps=4000, seed=1):
    if len(xs) < 2:
        return None
    rng = random.Random(seed)
    ms = sorted(st.mean(rng.choice(xs) for _ in xs) for _ in range(reps))
    return [round(ms[int(0.025 * reps)], 2), round(ms[int(0.975 * reps) - 1], 2)]


def pairwise(rows, dim="overall"):
    by = {}
    for r in rows:
        if r[dim] is not None:
            by.setdefault(r["rater"], {})[r["video"]] = r[dim]
    videos = sorted({v for d in by.values() for v in d})
    out = []
    for a, b in itertools.combinations(videos, 2):
        wins = sum(1 for d in by.values() if a in d and b in d and d[a] > d[b])
        loss = sum(1 for d in by.values() if a in d and b in d and d[a] < d[b])
        out.append({"a": a, "b": b, "a_better": wins, "b_better": loss, "p": binom_two_sided(min(wins, loss), wins + loss)})
    out.sort(key=lambda x: x["p"])
    m = len(out)
    for i, x in enumerate(out):                          # Holm step-down
        x["p_holm"] = round(min(1.0, max(x["p"] * (m - i), out[i - 1]["p_holm"] if i else 0)), 4)
        x["p"] = round(x["p"], 4)
    return out


def summarize(rows, key=None):
    name = (lambda v: f"{v}={key[v].get('path') or key[v]['source']}") if key else (lambda v: v)
    out = {"n_rows": len(rows), "raters": len({r["rater"] for r in rows if any(r[d] is not None for d in DIMS+("rank",))}), "per_video": {}}
    for v in sorted({r["video"] for r in rows}):
        rec = {}
        for dmn in DIMS:
            xs = [r[dmn] for r in rows if r["video"] == v and r[dmn] is not None]
            rec[dmn] = {"n": len(xs), "mean": round(st.mean(xs), 3) if xs else None, "ci95": boot_ci(xs)}
        out["per_video"][name(v)] = rec
    fr = friedman(rows)
    if "mean_rank" in fr:
        fr["mean_rank"] = {name(v): x for v, x in fr["mean_rank"].items()}
    out["friedman_rank"] = fr
    out["pairwise_overall"] = [{**x, "a": name(x["a"]), "b": name(x["b"])} for x in pairwise(rows)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--key")
    a = ap.parse_args()
    key = json.load(open(a.key, encoding="utf-8"))["key"] if a.key else None
    print(json.dumps(summarize(load(a.csv), key), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
