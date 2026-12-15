"""Single-writer paid-call ledger with reservation before submission.

Rules it enforces (handoff §8.2, AGENTS.md "资源与执行"):

* Money is reserved *before* a paid task is submitted; a reservation that would
  exceed any cap is refused, so the cap is never discovered after the fact.
* One live attempt per logical job. A new attempt is allowed only after the
  previous ones ended in failed / cancelled / expired / released. A quality
  re-generation of a *successful* video is a new logical job, not a retry.
* A submit that timed out is SUBMIT_UNCERTAIN: no new attempt for that job until
  someone reconciles it against the provider's task list (no blind resubmits).
* Unknown cost is never booked as zero: a finished attempt without an actual
  amount keeps its reservation counted against the budget.

Storage: an append-only `events.jsonl` (the source of truth) plus `calls.csv`,
regenerated after each write with the columns of templates/call_ledger.csv.
All writes happen under an exclusive file lock.
"""

from __future__ import annotations

import csv
import io
import json
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

CSV_COLUMNS = [
    "wave_id", "experiment_id", "group", "logical_job_id", "attempt_id", "operation",
    "input_hash", "model_version", "provider_job_id", "submitted_at", "status",
    "output_seconds", "image_count", "input_video_seconds", "review_units",
    "billing_units", "currency", "reserved_amount", "actual_amount", "cost_status",
    "conditioned_on", "output_hash", "failure_reason",
]

OPEN = {"RESERVED", "SUBMITTED", "SUBMIT_UNCERTAIN"}
TERMINAL = {"SUCCEEDED", "FAILED", "CANCELLED", "EXPIRED", "RELEASED"}
RETRYABLE_AFTER = {"FAILED", "CANCELLED", "EXPIRED", "RELEASED"}
COST_STATUS = {"ACTUAL", "ESTIMATED", "UNKNOWN", "NOT_CHARGED"}


class BudgetExceeded(RuntimeError):
    pass


class LedgerError(RuntimeError):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as fh:
        if os.name == "nt":  # pragma: no cover - exercised only on Windows
            import msvcrt
            while True:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class Ledger:
    """budget example:
    {"currency": "CNY", "max_total_amount": 300,
     "operations": {"video": {"max_amount": 200, "max_tasks": 12, "max_output_seconds": 180,
                              "max_concurrent": 3},
                    "image": {"max_amount": 60}}}
    """

    def __init__(self, directory, budget: dict):
        self.dir = Path(directory)
        self.events_path = self.dir / "events.jsonl"
        self.csv_path = self.dir / "calls.csv"
        self.lock_path = self.dir / ".lock"
        if not budget.get("currency"):
            raise LedgerError("budget needs a currency")
        if not isinstance(budget.get("max_total_amount"), (int, float)):
            raise LedgerError("budget needs a numeric max_total_amount (unknown is not unlimited)")
        self.budget = budget

    # ------------------------------------------------------------ state
    def _events(self):
        if not self.events_path.exists():
            return []
        lines = self.events_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(l) for l in lines if l.strip()]

    def attempts(self) -> dict:
        state = {}
        for ev in self._events():
            aid = ev["attempt_id"]
            if ev["event"] == "reserve":
                state[aid] = {k: v for k, v in ev.items() if k not in ("event", "ts")}
                state[aid]["status"] = "RESERVED"
                state[aid]["reserved_at"] = ev["ts"]
            else:
                rec = state[aid]
                for k, v in ev.items():
                    if k not in ("event", "ts", "attempt_id"):
                        rec[k] = v
        return state

    @staticmethod
    def committed(rec) -> float:
        if rec["status"] == "RELEASED":
            return 0.0
        if rec["status"] in OPEN:
            return float(rec["reserved_amount"])
        if rec.get("actual_amount") is not None:
            return float(rec["actual_amount"])
        return float(rec["reserved_amount"])  # finished, cost unknown: keep it counted

    def summary(self) -> dict:
        atts = self.attempts()
        by_op = {}
        for rec in atts.values():
            op = by_op.setdefault(rec["operation"], {"committed": 0.0, "actual": 0.0, "open_reserved": 0.0,
                                                     "tasks": 0, "output_seconds": 0.0, "in_flight": 0,
                                                     "unknown_cost": 0})
            c = self.committed(rec)
            op["committed"] += c
            if rec["status"] != "RELEASED":
                op["tasks"] += 1
                op["output_seconds"] += float(rec.get("output_seconds") or 0)
            if rec["status"] in OPEN:
                op["open_reserved"] += c
                op["in_flight"] += 1
            elif rec.get("actual_amount") is not None:
                op["actual"] += float(rec["actual_amount"])
            elif rec["status"] != "RELEASED":
                op["unknown_cost"] += 1
        total = sum(v["committed"] for v in by_op.values())
        return {"currency": self.budget["currency"], "max_total_amount": self.budget["max_total_amount"],
                "committed_total": round(total, 4),
                "remaining_total": round(self.budget["max_total_amount"] - total, 4),
                "by_operation": {k: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()}
                                 for k, v in by_op.items()}}

    # ------------------------------------------------------------ writes
    def _append(self, event: dict):
        event = {"ts": _now(), **event}
        with open(self.events_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self._write_csv()

    def _write_csv(self):
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
        w.writeheader()
        for rec in self.attempts().values():
            row = {k: rec.get(k) for k in CSV_COLUMNS}
            row["currency"] = self.budget["currency"]
            row["conditioned_on"] = ";".join(rec.get("conditioned_on") or [])
            w.writerow({k: "" if v is None else v for k, v in row.items()})
        tmp = self.csv_path.with_suffix(".csv.tmp")
        tmp.write_text(buf.getvalue(), encoding="utf-8")
        os.replace(tmp, self.csv_path)

    def reserve(self, *, logical_job_id, operation, reserved_amount, model_version,
                wave_id=None, experiment_id=None, group=None, input_hash=None,
                output_seconds=None, image_count=None, input_video_seconds=None,
                review_units=None, conditioned_on=None) -> str:
        if not isinstance(reserved_amount, (int, float)) or reserved_amount < 0:
            raise LedgerError("reserved_amount must be a known non-negative number")
        with _locked(self.lock_path):
            atts = self.attempts()
            prior = [r for r in atts.values() if r["logical_job_id"] == logical_job_id]
            blocking = [r for r in prior if r["status"] not in RETRYABLE_AFTER]
            if blocking:
                b = blocking[-1]
                raise LedgerError(
                    f"{logical_job_id} already has attempt {b['attempt_id']} in {b['status']}; "
                    + ("reconcile it with the provider first" if b["status"] == "SUBMIT_UNCERTAIN"
                       else "a new video after a success is a new logical job"))

            summ = self.summary()
            total_after = summ["committed_total"] + reserved_amount
            if total_after > self.budget["max_total_amount"] + 1e-9:
                raise BudgetExceeded(f"total would be {total_after:.2f} > cap {self.budget['max_total_amount']}")
            caps = self.budget.get("operations", {}).get(operation, {})
            cur = summ["by_operation"].get(operation, {"committed": 0, "tasks": 0, "output_seconds": 0, "in_flight": 0})
            checks = [
                ("max_amount", cur["committed"] + reserved_amount),
                ("max_tasks", cur["tasks"] + 1),
                ("max_output_seconds", cur["output_seconds"] + float(output_seconds or 0)),
                ("max_concurrent", cur["in_flight"] + 1),
            ]
            for key, value in checks:
                if key in caps and value > caps[key] + 1e-9:
                    raise BudgetExceeded(f"{operation}.{key}: would be {value} > cap {caps[key]}")

            attempt_id = f"{logical_job_id}#a{len(prior) + 1}"
            self._append({
                "event": "reserve", "attempt_id": attempt_id, "logical_job_id": logical_job_id,
                "operation": operation, "reserved_amount": float(reserved_amount),
                "model_version": model_version, "wave_id": wave_id, "experiment_id": experiment_id,
                "group": group, "input_hash": input_hash, "output_seconds": output_seconds,
                "image_count": image_count, "input_video_seconds": input_video_seconds,
                "review_units": review_units, "conditioned_on": list(conditioned_on or []),
                "cost_status": "ESTIMATED",
            })
            return attempt_id

    def _transition(self, attempt_id, allowed_from, event, **fields):
        with _locked(self.lock_path):
            atts = self.attempts()
            if attempt_id not in atts:
                raise LedgerError(f"unknown attempt {attempt_id}")
            status = atts[attempt_id]["status"]
            if status not in allowed_from:
                raise LedgerError(f"{attempt_id}: cannot {event} from {status}")
            self._append({"event": event, "attempt_id": attempt_id, **fields})

    def mark_submitted(self, attempt_id, provider_job_id):
        if not provider_job_id:
            raise LedgerError("a submitted attempt needs the provider's task id")
        self._transition(attempt_id, {"RESERVED", "SUBMIT_UNCERTAIN"}, "submitted",
                         status="SUBMITTED", provider_job_id=provider_job_id, submitted_at=_now())

    def mark_submit_uncertain(self, attempt_id, reason):
        self._transition(attempt_id, {"RESERVED"}, "submit_uncertain",
                         status="SUBMIT_UNCERTAIN", failure_reason=reason)

    def release(self, attempt_id, reason):
        """Nothing was created at the provider (validated before sending, or a
        confirmed rejection without a task id): the reservation is returned."""
        self._transition(attempt_id, {"RESERVED", "SUBMIT_UNCERTAIN"}, "release",
                         status="RELEASED", failure_reason=reason, cost_status="NOT_CHARGED",
                         actual_amount=0.0)

    def finish(self, attempt_id, status, *, actual_amount=None, cost_status=None,
               billing_units=None, output_hash=None, failure_reason=None):
        status = status.upper()
        if status not in TERMINAL - {"RELEASED"}:
            raise LedgerError(f"bad terminal status {status}")
        if cost_status is None:
            cost_status = "ACTUAL" if actual_amount is not None else "UNKNOWN"
        if cost_status not in COST_STATUS:
            raise LedgerError(f"bad cost_status {cost_status}")
        if cost_status in ("ACTUAL", "NOT_CHARGED") and actual_amount is None:
            raise LedgerError(f"cost_status {cost_status} needs actual_amount (0 for NOT_CHARGED)")
        self._transition(attempt_id, {"SUBMITTED"}, "finish", status=status,
                         actual_amount=actual_amount, cost_status=cost_status,
                         billing_units=billing_units, output_hash=output_hash,
                         failure_reason=failure_reason)
