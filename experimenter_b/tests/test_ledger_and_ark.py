import csv
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from m2a_b import ledger as L  # noqa: E402
from m2a_b import pricing as P  # noqa: E402
from m2a_b import seedance_ark as A  # noqa: E402

TEMPLATE = HERE.parents[1] / "templates" / "call_ledger.csv"
BUDGET = {"currency": "CNY", "max_total_amount": 300,
          "operations": {"video": {"max_amount": 200, "max_tasks": 10, "max_output_seconds": 150,
                                   "max_concurrent": 3}}}
STD = "doubao-seedance-2-0-260128"
MINI = "doubao-seedance-2-0-mini-260615"


class TmpDir(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)


class TestPricing(unittest.TestCase):
    def test_reproduces_official_5s_examples(self):
        for (model, res), official in P.OFFICIAL_5S_EXAMPLES.items():
            self.assertAlmostEqual(P.estimate_cost(model, res, 5, method="official")["cost_cny"], official,
                                   delta=0.006, msg=f"{model} {res}")

    def test_observed_billing_frames(self):
        # real bill on this account: mini 720p 5 s -> 108900 completion tokens
        self.assertEqual(P.estimate_tokens("720p", 5), 108900)
        self.assertAlmostEqual(P.unit_price("doubao-seedance-2-0-mini-260615", "720p"), 23.0)

    def test_bounds(self):
        with self.assertRaises(ValueError):
            P.estimate_cost("seedance-2.0", "720p", 3)
        with self.assertRaises(KeyError):
            P.estimate_cost("seedance-2.0-mini", "1080p", 5)


class TestLedger(TmpDir):
    def test_csv_matches_template_columns(self):
        with open(TEMPLATE, encoding="utf-8") as fh:
            self.assertEqual(next(csv.reader(fh)), L.CSV_COLUMNS)

    def test_lifecycle_and_accounting(self):
        led = L.Ledger(self.tmp, BUDGET)
        a = led.reserve(logical_job_id="W01/D01/ref/c1", operation="video", reserved_amount=14.9,
                        model_version=STD, output_seconds=15)
        self.assertEqual(led.summary()["committed_total"], 14.9)
        led.mark_submitted(a, "cgt-123")
        led.finish(a, "SUCCEEDED", actual_amount=14.904, billing_units=324000)
        s = led.summary()
        self.assertAlmostEqual(s["committed_total"], 14.904)
        with open(self.tmp / "calls.csv", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(rows[0]["provider_job_id"], "cgt-123")
        self.assertEqual(rows[0]["status"], "SUCCEEDED")
        self.assertEqual(rows[0]["currency"], "CNY")

    def test_no_second_attempt_while_live_or_after_success(self):
        led = L.Ledger(self.tmp, BUDGET)
        a = led.reserve(logical_job_id="j1", operation="video", reserved_amount=5, model_version=STD)
        with self.assertRaises(L.LedgerError):
            led.reserve(logical_job_id="j1", operation="video", reserved_amount=5, model_version=STD)
        led.mark_submitted(a, "t1")
        led.finish(a, "SUCCEEDED", actual_amount=5)
        with self.assertRaises(L.LedgerError):
            led.reserve(logical_job_id="j1", operation="video", reserved_amount=5, model_version=STD)

    def test_retry_after_failure_gets_new_attempt_id(self):
        led = L.Ledger(self.tmp, BUDGET)
        a = led.reserve(logical_job_id="j1", operation="video", reserved_amount=5, model_version=STD)
        led.mark_submitted(a, "t1")
        led.finish(a, "FAILED", failure_reason="InternalError")   # cost unknown -> stays counted
        self.assertEqual(led.summary()["committed_total"], 5)
        b = led.reserve(logical_job_id="j1", operation="video", reserved_amount=5, model_version=STD)
        self.assertEqual(b, "j1#a2")
        self.assertEqual(led.summary()["committed_total"], 10)

    def test_uncertain_submit_blocks_until_reconciled(self):
        led = L.Ledger(self.tmp, BUDGET)
        a = led.reserve(logical_job_id="j1", operation="video", reserved_amount=5, model_version=STD)
        led.mark_submit_uncertain(a, "timeout")
        with self.assertRaises(L.LedgerError):
            led.reserve(logical_job_id="j1", operation="video", reserved_amount=5, model_version=STD)
        led.mark_submitted(a, "found-in-task-list")
        self.assertEqual(led.attempts()[a]["status"], "SUBMITTED")

    def test_caps(self):
        led = L.Ledger(self.tmp, BUDGET)
        with self.assertRaises(L.BudgetExceeded):
            led.reserve(logical_job_id="big", operation="video", reserved_amount=201, model_version=STD)
        with self.assertRaises(L.BudgetExceeded):
            led.reserve(logical_job_id="long", operation="video", reserved_amount=1, model_version=STD,
                        output_seconds=151)
        ids = [led.reserve(logical_job_id=f"c{i}", operation="video", reserved_amount=1, model_version=STD)
               for i in range(3)]
        with self.assertRaises(L.BudgetExceeded):  # personal-account concurrency 3
            led.reserve(logical_job_id="c4", operation="video", reserved_amount=1, model_version=STD)
        led.release(ids[0], "never sent")
        led.reserve(logical_job_id="c4", operation="video", reserved_amount=1, model_version=STD)
        with self.assertRaises(L.BudgetExceeded):
            led.reserve(logical_job_id="img", operation="image", reserved_amount=299, model_version="x")

    def test_unknown_budget_is_not_unlimited(self):
        with self.assertRaises(L.LedgerError):
            L.Ledger(self.tmp, {"currency": "CNY", "max_total_amount": None})


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, method, url, body, headers, timeout):
        self.calls.append((method, url, body, headers))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class TestArk(TmpDir):
    def img(self):
        return self._ffmpeg_img("panel1.png", 1376, 768)

    def _ffmpeg_img(self, name, w, h):
        import subprocess
        out = self.tmp / name
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"color=white:s={w}x{h}",
                        "-frames:v", "1", str(out)], check=True)
        return out

    def test_image_dimension_checks(self):
        ok_png, ok_jpg = self._ffmpeg_img("ok.png", 1376, 768), self._ffmpeg_img("ok.jpg", 640, 360)
        self.assertEqual(A.image_size(ok_png.read_bytes()), (1376, 768))
        self.assertEqual(A.image_size(ok_jpg.read_bytes()), (640, 360))
        with self.assertRaises(A.RequestError):  # storyboard row crop: aspect 3.58
            A.image_ref(self._ffmpeg_img("row.png", 1376, 384))
        with self.assertRaises(A.RequestError):  # side below 300 px
            A.image_ref(self._ffmpeg_img("small.png", 200, 200))
        self.assertTrue(A.image_ref(ok_jpg).startswith("data:image/jpeg;base64,"))

    def test_upstream_like_reference_payload(self):
        p = A.build_create_payload(model=STD, prompt="storyboard + script", mode="reference",
                                   images=[self.img()], duration=15)
        self.assertEqual(p["content"][1]["role"], "reference_image")
        self.assertTrue(p["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual((p["resolution"], p["ratio"], p["generate_audio"]), ("720p", "16:9", True))
        self.assertEqual(A.payload_hash(p), A.payload_hash(dict(p)))

    def test_first_last_frame_roles_and_validation(self):
        p = A.build_create_payload(model=MINI, prompt="x", mode="first_last_frame",
                                   images=["https://e.x/a.png", "https://e.x/b.png"], duration=5,
                                   return_last_frame=True)
        self.assertEqual([c.get("role") for c in p["content"][1:]], ["first_frame", "last_frame"])
        self.assertTrue(p["return_last_frame"])
        for bad in (dict(mode="first_frame", images=[]), dict(mode="reference", images=["u"] * 10),
                    dict(mode="text", images=["u"]), dict(mode="text", images=[], duration=3),
                    dict(mode="text", images=[], resolution="1080p")):
            kw = dict(model=MINI, prompt="x", duration=5) | bad
            with self.assertRaises(A.RequestError, msg=str(bad)):
                A.build_create_payload(**kw)

    def test_prompt_length_warning(self):
        self.assertTrue(A.prompt_warnings("word " * 1200))
        self.assertFalse(A.prompt_warnings("word " * 200))

    def test_submit_tracked_success_and_reject(self):
        led = L.Ledger(self.tmp / "ledger", BUDGET)
        payload = A.build_create_payload(model=STD, prompt="x", mode="text", duration=5)
        client = A.ArkClient("sk-SECRET-123", transport=FakeTransport([(200, {"id": "cgt-1"}),
                                                           (400, {"error": {"code": "InvalidParameter"}})]))
        attempt, task = A.submit_tracked(client, led, payload, logical_job_id="j1")
        self.assertEqual(task, "cgt-1")
        self.assertAlmostEqual(led.attempts()[attempt]["reserved_amount"], round(108900 * 46 / 1e6, 4))
        self.assertNotIn("SECRET", (self.tmp / "ledger" / "events.jsonl").read_text())  # key never logged
        self.assertEqual(client.transport.calls[0][3]["Authorization"], "Bearer sk-SECRET-123")
        with self.assertRaises(A.RequestError):
            A.submit_tracked(client, led, payload, logical_job_id="j2")
        self.assertEqual(led.attempts()["j2#a1"]["status"], "RELEASED")

    def test_submit_timeout_is_uncertain_not_retried(self):
        led = L.Ledger(self.tmp / "ledger", BUDGET)
        payload = A.build_create_payload(model=STD, prompt="x", mode="text", duration=5)
        client = A.ArkClient("k", transport=FakeTransport([TimeoutError("read timed out")]))
        with self.assertRaises(TimeoutError):
            A.submit_tracked(client, led, payload, logical_job_id="j1")
        self.assertEqual(led.attempts()["j1#a1"]["status"], "SUBMIT_UNCERTAIN")
        with self.assertRaises(L.LedgerError):
            A.submit_tracked(client, led, payload, logical_job_id="j1")

    def test_finish_from_task_billing(self):
        led = L.Ledger(self.tmp / "ledger", BUDGET)
        a = led.reserve(logical_job_id="j1", operation="video", reserved_amount=5, model_version=STD)
        led.mark_submitted(a, "t1")
        A.finish_from_task(led, a, {"id": "t1", "status": "succeeded", "usage": {"completion_tokens": 108000}}, 46.0)
        self.assertAlmostEqual(led.attempts()[a]["actual_amount"], 4.968)
        b = led.reserve(logical_job_id="j2", operation="video", reserved_amount=5, model_version=STD)
        led.mark_submitted(b, "t2")
        A.finish_from_task(led, b, {"id": "t2", "status": "failed",
                                    "error": {"code": "OutputVideoSensitiveContentDetected", "message": "x"}}, 46.0)
        self.assertEqual(led.attempts()[b]["cost_status"], "NOT_CHARGED")


if __name__ == "__main__":
    unittest.main()
