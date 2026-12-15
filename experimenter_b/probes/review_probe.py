"""Probe: can ecnu-max answer fact questions about a video from sampled frames?

Not a calibration (J01): one video, a handful of questions whose answers were
fixed by a human looking at the same frames before the call. Frames are sent in
time order as separate images with their timestamps.
usage: python probes/review_probe.py <frames_dir> <questions.json> <out.json>
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2a_b import ecnu_llm  # noqa: E402

frames = sorted(Path(sys.argv[1]).glob("f*.jpg"))
qs = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
parts = []
for i, f in enumerate(frames):
    parts.append({"type": "text", "text": f"Frame at t={i}s:"})
    parts.append(ecnu_llm.image_part(f))
ask = "\n".join(f"{q['id']}: {q['q']}" for q in qs["questions"])
parts.append({"type": "text", "text": (
    "These are frames sampled once per second from one generated animation video, in time order.\n"
    "Answer each question with YES, NO or UNSURE and cite the frame times you used. "
    "Output only JSON: {\"answers\": [{\"id\": ..., \"answer\": ..., \"frames\": [...], \"why\": ...}]}\n" + ask)})
t0 = time.time()
resp = ecnu_llm.chat([{"role": "user", "content": parts}], model="ecnu-max")
raw = ecnu_llm.text_of(resp)
s, e = raw.find("{"), raw.rfind("}")
ans = json.loads(raw[s:e + 1])["answers"]
norm = lambda x: "Q" + str(x).upper().lstrip("Q")  # model may answer 1 instead of "Q1"
got = {norm(a["id"]): str(a["answer"]).upper() for a in ans}
rows = [{"id": q["id"], "expected": q["expected"], "got": got.get(q["id"]),
         "match": got.get(q["id"]) == q["expected"]} for q in qs["questions"]]
out = {"model_reported": resp.get("model"), "usage": resp.get("usage"), "elapsed_s": round(time.time() - t0, 1),
       "n_frames": len(frames), "rows": rows, "matched": sum(r["match"] for r in rows), "total": len(rows),
       "raw_answers": ans}
Path(sys.argv[3]).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("model_reported", "elapsed_s", "matched", "total")}), *rows, sep="\n")
