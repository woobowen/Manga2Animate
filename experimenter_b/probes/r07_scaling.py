"""R07 scaling (SIMULATED, constructed pools): how many review units does VRLV verify, how many rounds,
how long does the search take, compared with reviewing everything -- beyond 3 x 3.

  python3 -m probes.r07_scaling       -> records/R07/scaling.json, records/R07/assets/scaling.svg|png

Pools: N positions x K candidates, V ~ U(0,1) per candidate, each unit passes independently with
probability p (candidates and seams alike).  Full review = N*K + (N-1)*K^2 units; exhaustive search
would enumerate K^N paths (reported, never run for large N).  200 pools per setting.
"""

from __future__ import annotations

import json
import random
import statistics as st
import subprocess
import time
from pathlib import Path

from m2a_b import lazyverify as LV, svgplot

OUT = Path(__file__).resolve().parents[1] / "records/R07"


def one(rng, n, k, p):
    pos = [[f"p{i}c{j}" for j in range(k)] for i in range(n)]
    score = {c: rng.random() for col in pos for c in col}
    verdict = {}

    def verify(us):
        for u in us:
            verdict.setdefault(u, LV.PASS if rng.random() < p else LV.FAIL)
        return {u: verdict[u] for u in us}
    t0 = time.perf_counter()
    out = LV.lazy_verify(pos, score, verify)
    dt = time.perf_counter() - t0
    return len(out.order), len(out.rounds), dt, out.status == "QUALIFIED"


def main():
    rng = random.Random(20261213)
    rows = []
    for n, k in ((3, 3), (5, 3), (10, 3), (20, 2), (20, 3), (10, 5)):
        for p in (0.95, 0.8, 0.6):
            res = [one(rng, n, k, p) for _ in range(200)]
            full = n * k + (n - 1) * k * k
            rows.append({"N": n, "K": k, "p_pass": p, "full_units": full, "paths": k ** n,
                         "vrlv_units_mean": round(st.mean(r[0] for r in res), 2),
                         "vrlv_units_p90": sorted(r[0] for r in res)[int(0.9 * 199)],
                         "share_of_full": round(st.mean(r[0] for r in res) / full, 3),
                         "rounds_mean": round(st.mean(r[1] for r in res), 2),
                         "search_ms_median": round(1000 * st.median(r[2] for r in res), 3),
                         "qualified_rate": round(st.mean(r[3] for r in res), 3)})
            print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scaling.json").write_text(json.dumps({"kind": "SIMULATED_CONSTRUCTED_POOLS", "rows": rows}, indent=1) + "\n", encoding="utf-8")
    pts = [{"x": r["full_units"], "y": r["vrlv_units_mean"], "label": f"N{r['N']}K{r['K']}" if r["p_pass"] == 0.8 else "",
            "series": f"单元合格率 {r['p_pass']}"} for r in rows]
    (OUT / "assets").mkdir(exist_ok=True)
    svgplot.scatter(pts, OUT / "assets/scaling.svg", "模拟：按需评审核验的单元数与全量单元数（构造池）",
                    "全量评审单元数 NK+(N-1)K²", "VRLV 平均核验单元数", width=860, height=500)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(OUT / "assets/scaling.svg"), str(OUT / "assets/scaling.png")], check=True)


if __name__ == "__main__":
    main()
