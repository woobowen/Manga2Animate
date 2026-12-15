"""One-off (2026-12-13): add prompt_variant / sample_id / facts_version to Phase-1 review logs.

Phase-1 calls were logged before these fields existed; they are derived from the call
tags (which encode step, variant and repeat) and marked "backfilled": true.  The cache
keys are not touched, so cached answers stay valid.
"""
import json
import re
from pathlib import Path

B = Path(__file__).resolve().parents[1]


def derive(tag):
    parts = tag.split("/")
    step = parts[0]
    if step == "R02":
        kind = parts[1]
        variant = {"segment": "J1", "control": "J1", "seam": "J1-seam", "pair": "J1-pair"}[kind]
        sample = "repeat1" if kind == "control" and parts[2] == "repeat" else (parts[2] if kind == "control" else "s1")
        return variant, sample, "2"
    if step == "R02b":
        variant = parts[1] if "seam" not in tag else "J1-seam"
        return variant, parts[2], "2"
    if step == "R02c":
        if re.match(r"v\d", parts[1]):
            return parts[2], parts[3], parts[1].lstrip("v")
        return parts[1], parts[2], "2.1"
    if step == "R02d":
        return parts[2], parts[3], parts[1].lstrip("v")
    return None, None, None


def main():
    log = B / "records/review_calls.jsonl"
    out = []
    for line in log.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("prompt_variant") is None:
            v, s, f = derive(r["tag"])
            r.update(prompt_variant=v, sample_id=s, facts_version=f, backfilled=True)
            c = B / "records/judge_cache" / f"{r['key']}.json"
            rec = json.loads(c.read_text(encoding="utf-8"))
            rec.update(prompt_variant=v, sample_id=s, facts_version=f, backfilled=True)
            c.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        out.append(json.dumps(r, ensure_ascii=False))
    log.write_text("\n".join(out) + "\n", encoding="utf-8")
    from collections import Counter
    print(Counter((json.loads(x)["prompt_variant"], json.loads(x)["facts_version"]) for x in out))


if __name__ == "__main__":
    main()
