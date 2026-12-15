"""Ledger-tracked execution of planned Seedance jobs, one job at a time.

    python -m m2a_b.runner check     PLAN                    # rebuild payloads, compare frozen hashes (offline)
    python -m m2a_b.runner submit    PLAN --job ID [--execute]   # without --execute: dry run only
    python -m m2a_b.runner wait      PLAN --job ID           # poll, download, probe, book cost, write run record
    python -m m2a_b.runner status    PLAN                    # ledger summary + per-job state
    python -m m2a_b.runner reconcile PLAN [--bind ATTEMPT TASK_ID | --release-not-created ATTEMPT --note WHY]
    python -m m2a_b.runner import-existing PLAN --task-id ID --note TEXT  # book a task someone else ran

Paths inside the plan are relative to the repository root. ARK_API_KEY comes from
the environment only. Videos go to the plan's output_dir (keep it under
private_data/: they are derived from copyrighted manga).

Safety rules:
  * submit refuses if the rebuilt payload's hash differs from the frozen hash
    (inputs changed after review), or if the wave cap / ledger caps would be exceeded;
  * one job per submit call; a job already reserved/submitted is never resubmitted;
  * result URLs expire after 24 h, so `wait` downloads as soon as the task succeeds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from . import pricing
from . import seedance_ark as A
from .ledger import Ledger

ROOT = Path(__file__).resolve().parents[2]
TERMINAL = {"succeeded", "failed", "cancelled", "expired"}


# ------------------------------------------------------------------ plan
def load_plan(path):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("wave_id", "wave_cap_cny", "ledger_dir", "budget", "output_dir", "records_dir", "jobs"):
        if key not in plan:
            raise SystemExit(f"plan is missing {key!r}")
    return plan


def job_of(plan, job_id):
    for j in plan["jobs"]:
        if j["logical_job_id"] == job_id:
            return j
    raise SystemExit(f"no job {job_id!r} in plan")


def build_payload(job):
    prompt = (ROOT / job["prompt_file"]).read_text(encoding="utf-8")
    return A.build_create_payload(
        model=job["model"], prompt=prompt, mode=job["mode"],
        images=[ROOT / p for p in job.get("images", [])], duration=job["duration"],
        resolution=job["resolution"], ratio=job.get("ratio", "16:9"),
        generate_audio=job.get("generate_audio", True), watermark=job.get("watermark", False),
        return_last_frame=job.get("return_last_frame", False))


def ledger_of(plan):
    return Ledger(ROOT / plan["ledger_dir"], plan["budget"])


def attempts_for(ledger, job_id):
    return [a for a in ledger.attempts().values() if a["logical_job_id"] == job_id]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "format=duration:stream=codec_type,width,height,r_frame_rate,nb_frames",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True)
    data = json.loads(out.stdout)
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), {})
    num, _, den = (video.get("r_frame_rate") or "0/1").partition("/")
    return {"width": video.get("width"), "height": video.get("height"),
            "fps": round(int(num) / int(den or 1), 3) if num else None,
            "nb_frames": int(video["nb_frames"]) if video.get("nb_frames", "").isdigit() else None,
            "duration_s": round(float(data["format"]["duration"]), 3),
            "has_audio": any(s["codec_type"] == "audio" for s in data["streams"])}


def client_from_env(transport=None, timeout=60):
    return A.ArkClient(os.environ.get("ARK_API_KEY"), transport=transport, timeout=timeout)


# ------------------------------------------------------------------ commands
def cmd_check(plan, args, out=print):
    total = 0.0
    for j in plan["jobs"]:
        payload = build_payload(j)
        h = A.payload_hash(payload)
        est = A.estimate(payload)
        total += est["cost_cny"]
        ok = h == j.get("expected_input_hash")
        warns = A.prompt_warnings(payload["content"][0]["text"])
        out(f"{j['logical_job_id']}: hash {'OK' if ok else 'MISMATCH'} {h[:12]} | {payload['model']} "
            f"{payload['duration']}s {payload['resolution']} | est {est['cost_cny']} CNY"
            + (f" | WARN {warns}" if warns else ""))
    out(f"plan total estimate {round(total, 2)} CNY; wave cap {plan['wave_cap_cny']} CNY")
    return total


def cmd_submit(plan, args, client=None, out=print):
    job = job_of(plan, args.job)
    payload = build_payload(job)
    h = A.payload_hash(payload)
    if h != job.get("expected_input_hash"):
        raise SystemExit(f"input hash {h[:12]} != frozen {str(job.get('expected_input_hash'))[:12]}: "
                         "inputs changed since review, re-freeze the plan first")
    est = A.estimate(payload)
    led = ledger_of(plan)
    prior = attempts_for(led, job["logical_job_id"])
    if any(a["status"] not in ("FAILED", "CANCELLED", "EXPIRED", "RELEASED") for a in prior):
        raise SystemExit(f"{job['logical_job_id']} already has a live or successful attempt: "
                         f"{[(a['attempt_id'], a['status']) for a in prior]}")
    wave_committed = sum(Ledger.committed(a) for a in led.attempts().values() if a.get("wave_id") == plan["wave_id"])
    if wave_committed + est["cost_cny"] > plan["wave_cap_cny"] + 1e-9:
        raise SystemExit(f"wave {plan['wave_id']} would reach {wave_committed + est['cost_cny']:.2f} "
                         f"> cap {plan['wave_cap_cny']}")
    out(json.dumps({"job": job["logical_job_id"], "request": A.describe(payload), "estimate_cny": est["cost_cny"],
                    "wave_committed_before": round(wave_committed, 4)}, ensure_ascii=False, indent=2))
    if not args.execute:
        out("DRY RUN: nothing submitted (add --execute to submit this one job)")
        return None
    # The request carries the image inline (~1.6 MB for a PNG storyboard); this link
    # uploads slowly, so the create call gets a long socket timeout.
    client = client or client_from_env(timeout=getattr(args, "create_timeout", 900))
    attempt, task_id = A.submit_tracked(
        client, led, payload, logical_job_id=job["logical_job_id"], wave_id=plan["wave_id"],
        experiment_id=job.get("card"), group=job.get("group"), conditioned_on=job.get("conditioned_on"))
    out(f"SUBMITTED {attempt} -> {task_id}")
    return attempt, task_id


def cmd_wait(plan, args, client=None, out=print, sleep=time.sleep, download=None):
    job = job_of(plan, args.job)
    led = ledger_of(plan)
    live = [a for a in attempts_for(led, job["logical_job_id"]) if a["status"] == "SUBMITTED"]
    if not live:
        raise SystemExit(f"{job['logical_job_id']}: no SUBMITTED attempt to wait for")
    att = live[-1]
    client = client or client_from_env()
    errors, task, started = 0, None, time.time()
    while True:
        try:
            code, task = client.get(att["provider_job_id"])
            errors = 0
        except Exception as e:  # network hiccup: keep polling, never resubmit
            errors += 1
            out(f"poll error {errors}: {e!r}")
            if errors >= 20:
                raise SystemExit("20 consecutive poll errors; the task is still booked as SUBMITTED, run wait again later")
            sleep(args.interval)
            continue
        status = task.get("status")
        out(f"{att['attempt_id']} {att['provider_job_id']} -> {status} ({int(time.time() - started)}s)")
        if status in TERMINAL:
            break
        if time.time() - started > args.timeout:
            raise SystemExit("wait timed out; the task is still booked as SUBMITTED, run wait again later")
        sleep(args.interval)

    out_dir = ROOT / plan["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = job["logical_job_id"].replace("/", "_") + "__" + att["attempt_id"].split("#")[-1]
    video_path, media, output_hash, download_error = None, None, None, None
    if status == "succeeded":
        url = (task.get("content") or {}).get("video_url")
        video_path = out_dir / f"{stem}.mp4"
        try:
            (download or _download)(url, video_path)
            output_hash = sha256_file(video_path)
            media = probe(video_path)
        except Exception as e:
            download_error = repr(e)
            out(f"DOWNLOAD FAILED within the 24 h window? {download_error}")
    unit = pricing.unit_price(job["model"], job["resolution"])
    A.finish_from_task(led, att["attempt_id"], task, unit, output_hash=output_hash)
    rec = run_record(plan, job, att, task, video_path, media, output_hash, download_error,
                     led.attempts()[att["attempt_id"]])
    rec_dir = ROOT / plan["records_dir"]
    rec_dir.mkdir(parents=True, exist_ok=True)
    (rec_dir / f"{stem}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out(json.dumps({k: rec[k] for k in ("execution_status", "actual_amount", "billing_units", "media_check")},
                   ensure_ascii=False))
    return rec


def _download(url, path):
    tmp = Path(str(path) + ".part")
    with urllib.request.urlopen(url, timeout=600) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    os.replace(tmp, path)


def media_check(job, media):
    if not media:
        return {"status": "NOT_CHECKED"}
    expect_w, expect_h = pricing.SIZES_16_9.get(job["resolution"], (None, None))
    problems = []
    if (media["width"], media["height"]) != (expect_w, expect_h):
        problems.append(f"size {media['width']}x{media['height']} != {expect_w}x{expect_h}")
    if media["fps"] and abs(media["fps"] - pricing.FPS) > 0.01:
        problems.append(f"fps {media['fps']} != {pricing.FPS}")
    if job["duration"] != -1 and abs(media["duration_s"] - job["duration"]) > 0.5:
        problems.append(f"duration {media['duration_s']} vs requested {job['duration']}")
    if job.get("generate_audio", True) and not media["has_audio"]:
        problems.append("no audio stream although generate_audio=true")
    return {"status": "OK" if not problems else "MISMATCH", "problems": problems}


def run_record(plan, job, att, task, video_path, media, output_hash, download_error, booked):
    """Fields follow templates/run_record.json; evaluation fields stay empty for reviewers."""
    status = task.get("status")
    return {
        "kind": "run_record", "schema_version": "2.0",
        "run_id": f"{plan['wave_id']}:{att['attempt_id']}", "experiment_id": job.get("card"),
        "group": job.get("group"), "logical_job_id": job["logical_job_id"], "attempt_id": att["attempt_id"],
        "provider_job_id": att["provider_job_id"], "operation": "video_generation",
        "model_and_version": task.get("model") or job["model"], "input_hash": att.get("input_hash"),
        "configuration_hash": att.get("input_hash"), "conditioned_on": job.get("conditioned_on", []),
        "source_panels": job.get("source_panels", []), "reference_assets": job.get("images", []),
        "prompt_file": job["prompt_file"], "generation_setting": job.get("generation_setting"),
        "evaluation_node": job.get("evaluation_node"), "comparison_contract_id": plan.get("comparison_contract_id"),
        "outputs": [_rel(video_path)] if video_path and output_hash else [],
        "output_hashes": [output_hash] if output_hash else [],
        "media": media, "media_check": media_check(job, media),
        "provider_echo": {k: task.get(k) for k in ("seed", "resolution", "ratio", "duration", "framespersecond",
                                                   "generate_audio", "service_tier", "created_at", "updated_at")},
        "timing": {"created_at": task.get("created_at"), "updated_at": task.get("updated_at"),
                   "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        "billing_units": booked.get("billing_units"), "actual_amount": booked.get("actual_amount"),
        "cost_status": booked.get("cost_status"), "currency": plan["budget"]["currency"],
        "failure_reason": booked.get("failure_reason") or download_error,
        "execution_status": "SUCCEEDED" if status == "succeeded" and output_hash else status.upper(),
        "result_audit_status": "NOT_REVIEWED", "candidate_or_selected_output": "raw_candidate",
        "observed_evidence": [], "fact_verdicts": [], "error_event_ids": [], "consistency_ids": [],
        "verdict_allowed_values": ["CORRECT", "INCORRECT", "UNKNOWN", "NOT_REQUIRED"],
    }


def _rel(path):
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def cmd_status(plan, args, out=print):
    led = ledger_of(plan)
    out(json.dumps(led.summary(), ensure_ascii=False, indent=2))
    for j in plan["jobs"]:
        atts = attempts_for(led, j["logical_job_id"])
        out(f"{j['logical_job_id']}: " + (", ".join(f"{a['attempt_id']}={a['status']}" for a in atts) or "not started"))


def cmd_reconcile(plan, args, client=None, out=print):
    led = ledger_of(plan)
    if args.bind:
        attempt_id, task_id = args.bind
        led.mark_submitted(attempt_id, task_id)
        out(f"bound {attempt_id} -> {task_id}")
        return
    if args.release_not_created:
        led.release(args.release_not_created, args.note)
        out(f"released {args.release_not_created}: {args.note}")
        return
    client = client or client_from_env()
    code, data = client.list(page_size=100)
    known = {a.get("provider_job_id") for a in led.attempts().values()}
    unbound = [t for t in data.get("items", []) if t["id"] not in known]
    uncertain = [a["attempt_id"] for a in led.attempts().values() if a["status"] == "SUBMIT_UNCERTAIN"]
    out(json.dumps({"provider_total": data.get("total"), "uncertain_attempts": uncertain,
                    "tasks_not_in_ledger": [{k: t.get(k) for k in ("id", "model", "status", "created_at", "duration",
                                                                   "resolution")} | {"tokens": (t.get("usage") or {}).get("completion_tokens")}
                                            for t in unbound]}, ensure_ascii=False, indent=2))


def cmd_import_existing(plan, args, client=None, out=print):
    """Book a task that was run outside this ledger (e.g. a teammate's test) at its real cost."""
    client = client or client_from_env()
    code, task = client.get(args.task_id)
    if task.get("status") not in TERMINAL:
        raise SystemExit(f"task {args.task_id} is {task.get('status')}, import it once it has finished")
    led = ledger_of(plan)
    unit = pricing.unit_price(task["model"], task.get("resolution", "720p"))
    tokens = (task.get("usage") or {}).get("completion_tokens") or 0
    amount = round(tokens * unit / 1e6, 4) if task["status"] == "succeeded" else 0.0
    att = led.reserve(logical_job_id=f"EXT/{args.task_id}", operation="video", reserved_amount=amount,
                      model_version=task["model"], wave_id="EXTERNAL", group=args.note,
                      output_seconds=task.get("duration"))
    led.mark_submitted(att, args.task_id)
    A.finish_from_task(led, att, task, unit)
    out(f"imported {args.task_id}: {task['status']}, {tokens} tokens, {amount} CNY")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check", "submit", "wait", "status", "reconcile", "import-existing"])
    ap.add_argument("plan")
    ap.add_argument("--job")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--interval", type=float, default=15)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--bind", nargs=2, metavar=("ATTEMPT_ID", "TASK_ID"))
    ap.add_argument("--release-not-created", metavar="ATTEMPT_ID",
                    help="after checking the provider task list: the uncertain submit created no task")
    ap.add_argument("--create-timeout", type=float, default=900)
    ap.add_argument("--task-id")
    ap.add_argument("--note", default="booked by import-existing")
    args = ap.parse_args(argv)
    plan = load_plan(args.plan)
    fn = {"check": cmd_check, "submit": cmd_submit, "wait": cmd_wait, "status": cmd_status,
          "reconcile": cmd_reconcile, "import-existing": cmd_import_existing}[args.command]
    fn(plan, args)


if __name__ == "__main__":
    main()
