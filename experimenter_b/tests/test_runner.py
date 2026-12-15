import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from m2a_b import runner as R  # noqa: E402
from m2a_b import seedance_ark as A  # noqa: E402
from m2a_b import pricing as P  # noqa: E402
from tests.test_ledger_and_ark import FakeTransport  # noqa: E402

STD = "doubao-seedance-2-0-260128"


def ff(*args):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


class TestRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = Path(tempfile.mkdtemp())
        ff("-f", "lavfi", "-i", "color=white:s=1376x768", "-frames:v", "1", str(cls.assets / "sb.png"))
        ff("-f", "lavfi", "-i", "testsrc=s=1280x720:r=24:d=4", "-f", "lavfi", "-i", "sine=d=4",
           "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(cls.assets / "v.mp4"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.assets)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "prompt.txt").write_text("storyboard prompt", encoding="utf-8")
        job = {"logical_job_id": "W99/D01/ref/c1", "card": "D01", "group": "g", "model": STD, "mode": "reference",
               "prompt_file": str(self.tmp / "prompt.txt"), "images": [str(self.assets / "sb.png")],
               "duration": 4, "resolution": "720p", "ratio": "16:9", "generate_audio": True}
        job["expected_input_hash"] = A.payload_hash(R.build_payload(job))
        self.plan = {"wave_id": "W99", "wave_cap_cny": 10, "ledger_dir": str(self.tmp / "ledger"),
                     "budget": {"currency": "CNY", "max_total_amount": 300,
                                "operations": {"video": {"max_amount": 200, "max_concurrent": 3}}},
                     "output_dir": str(self.tmp / "out"), "records_dir": str(self.tmp / "rec"), "jobs": [job]}
        self.logs = []

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def args(self, **kw):
        base = dict(job="W99/D01/ref/c1", execute=False, interval=0, timeout=60)
        return SimpleNamespace(**(base | kw))

    def client(self, responses):
        return A.ArkClient("sk-test", transport=FakeTransport(responses))

    def test_dry_run_submits_nothing(self):
        R.cmd_submit(self.plan, self.args(), client=self.client([]), out=self.logs.append)
        self.assertFalse((self.tmp / "ledger" / "events.jsonl").exists())
        self.assertIn("DRY RUN", self.logs[-1])

    def test_submit_wait_download_and_book(self):
        tokens = 97 * 1280 * 720 // 1024
        c = self.client([(200, {"id": "cgt-1"}), (200, {"status": "queued"}),
                         (200, {"id": "cgt-1", "model": STD, "status": "succeeded", "seed": 7,
                                "content": {"video_url": "fake://v"}, "usage": {"completion_tokens": tokens}})])
        R.cmd_submit(self.plan, self.args(execute=True), client=c, out=self.logs.append)
        with self.assertRaises(SystemExit):  # never a second live attempt
            R.cmd_submit(self.plan, self.args(execute=True), client=c, out=self.logs.append)
        rec = R.cmd_wait(self.plan, self.args(), client=c, out=self.logs.append, sleep=lambda s: None,
                         download=lambda url, path: shutil.copy(self.assets / "v.mp4", path))
        self.assertEqual(rec["execution_status"], "SUCCEEDED")
        self.assertEqual(rec["media_check"]["status"], "OK", rec["media_check"])
        self.assertAlmostEqual(rec["actual_amount"], round(tokens * 46 / 1e6, 4))
        self.assertEqual(rec["provider_echo"]["seed"], 7)
        self.assertTrue((self.tmp / "rec" / "W99_D01_ref_c1__a1.json").exists())
        self.assertNotIn("sk-test", (self.tmp / "ledger" / "events.jsonl").read_text())

    def test_hash_mismatch_and_wave_cap(self):
        (self.tmp / "prompt.txt").write_text("edited after review", encoding="utf-8")
        with self.assertRaises(SystemExit):
            R.cmd_submit(self.plan, self.args(execute=True), client=self.client([]), out=self.logs.append)
        (self.tmp / "prompt.txt").write_text("storyboard prompt", encoding="utf-8")
        self.plan["wave_cap_cny"] = 1
        with self.assertRaises(SystemExit):
            R.cmd_submit(self.plan, self.args(execute=True), client=self.client([]), out=self.logs.append)
        self.assertFalse((self.tmp / "ledger" / "events.jsonl").exists())

    def test_failed_task_without_download(self):
        c = self.client([(200, {"id": "cgt-2"}),
                         (200, {"id": "cgt-2", "status": "failed", "error": {"code": "InternalError", "message": "x"}})])
        R.cmd_submit(self.plan, self.args(execute=True), client=c, out=self.logs.append)
        rec = R.cmd_wait(self.plan, self.args(), client=c, out=self.logs.append, sleep=lambda s: None)
        self.assertEqual(rec["execution_status"], "FAILED")
        self.assertEqual(rec["cost_status"], "UNKNOWN")  # not booked as zero


if __name__ == "__main__":
    unittest.main()
