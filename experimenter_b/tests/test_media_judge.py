"""Offline tests for media sampling/metrics, storyboard splitting, judge parsing/caching and embeddings.

Synthetic inputs are made with ffmpeg in a temp dir; no network is used.
"""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from m2a_b import embed, judge, media, storyboard as sb


def ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True, capture_output=True)


class SamplingTest(unittest.TestCase):
    def test_uniform_centres_and_dedup(self):
        picks = media.plan_indices(361, 24.0, media.PLAN_1FPS)
        self.assertEqual(len(picks), 15)
        self.assertEqual(picks[0]["index"], 12)            # centre of the first second
        self.assertEqual(len({p["index"] for p in picks}), len(picks))

    def test_dense_key_window_and_reasons(self):
        picks = media.plan_indices(361, 24.0, media.PLAN_2FPS_DENSE, key_times=[5.0])
        times = [p["t"] for p in picks]
        self.assertIn(0.0, times)
        self.assertIn(15.0, times)
        dense = [p for p in picks if "key" in p["why"]]
        self.assertTrue(all(4.5 - 1e-6 <= p["t"] <= 5.5 + 1e-6 for p in dense))
        self.assertGreaterEqual(len(dense), 8)              # 8 fps over 1 s

    def test_window_and_seam_tail(self):
        picks = media.plan_indices(361, 24.0, media.PLAN_SEAM_TAIL, window=(2.75, 7.5))
        self.assertTrue(all(179 / 24 - 0.75 - 1e-3 <= p["t"] < 7.5 for p in picks))  # 0.75 s before the last frame
        self.assertEqual(picks[-1]["index"], 179)           # last frame strictly inside the window
        head = media.plan_indices(361, 24.0, media.PLAN_SEAM_HEAD, window=(2.75, 7.5))
        self.assertEqual(head[0]["index"], 66)


class MediaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        # 1 s black then 1 s white (one hard cut at 1.0 s), 24 fps, with 1 s tone + 1 s silence
        ff("-f", "lavfi", "-i", "color=black:s=320x180:r=24:d=1", "-f", "lavfi", "-i", "color=white:s=320x180:r=24:d=1",
           "-f", "lavfi", "-i", "sine=f=440:d=1:sample_rate=48000", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono",
           "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v];[3:a]atrim=0:1[s];[2:a][s]concat=n=2:v=0:a=1[a]",
           "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(d / "cut.mp4"))
        cls.video = d / "cut.mp4"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_probe_cut_static_audio(self):
        info = media.probe(self.video)
        self.assertEqual(info["n_frames"], 48)
        prof = media.motion_profile(self.video)
        cuts = media.detect_cuts(prof, info["fps"])
        self.assertEqual([c["t"] for c in cuts], [1.0])
        st = media.static_summary(prof, info["fps"], cuts, thresh=0.002)
        self.assertEqual(st["static_ratio"], 1.0)           # both shots are still, the cut is excluded
        au = media.audio_profile(self.video)
        self.assertGreater(au["active_ratio"], 0.4)
        self.assertLess(au["active_ratio"], 0.6)
        self.assertGreater(au["longest_quiet_s"], 0.8)

    def test_extract_exact_frames(self):
        with tempfile.TemporaryDirectory() as out:
            picks = media.plan_indices(48, 24.0, media.PLAN_1FPS)
            frames = media.extract_frames(self.video, picks, out, width=160)
            self.assertEqual([f["index"] for f in frames], [12, 36])
            self.assertTrue(all(Path(f["file"]).exists() for f in frames))

    def test_splice_reports_seams(self):
        with tempfile.TemporaryDirectory() as out:
            res = media.splice([self.video, self.video], Path(out) / "s.mp4", width=320, height=180)
            self.assertEqual(res["seams_s"], [2.0])
            self.assertEqual(media.probe(res["file"])["n_frames"], 96)
            self.assertTrue(res["verify"]["ok"])
            self.assertEqual(res["verify"]["output_frames"], 96)

    def test_splice_mismatched_audio_and_start(self):
        """Audio longer than video, a clip without audio and a non-zero start time must not shift seams."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            ff("-f", "lavfi", "-i", "testsrc=s=320x180:r=24:d=1", "-f", "lavfi", "-i", "sine=f=300:d=1.4",
               "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
               "-output_ts_offset", "0.25", str(d / "a.mp4"))
            ff("-f", "lavfi", "-i", "color=red:s=320x180:r=24:d=1.5", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(d / "b.mp4"))
            na, nb = media.probe(d / "a.mp4")["n_frames"], media.probe(d / "b.mp4")["n_frames"]
            res = media.splice([d / "a.mp4", d / "b.mp4", d / "a.mp4"], d / "s.mp4", width=320, height=180)
            self.assertEqual(res["seam_frames"], [na, na + nb])
            self.assertEqual(media.probe(res["file"])["n_frames"], 2 * na + nb)
            self.assertTrue(res["verify"]["ok"], res["verify"])
            dur = media.probe(res["file"])["duration"]
            self.assertLess(abs(dur - (2 * na + nb) / 24), 0.1)


class StoryboardTest(unittest.TestCase):
    def test_detect_panels_and_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "board.png"
            boxes = "".join(f",drawbox=x={20 + c * 330}:y={20 + r * 260}:w=300:h=220:color=black:t=4"
                            for r in range(2) for c in range(3))
            ff("-f", "lavfi", "-i", "color=white:s=1010x540", "-frames:v", "1", "-vf", boxes.lstrip(","), str(img))
            panels = sb.detect_panels(img, min_panel=100)
            self.assertEqual(len(panels), 6)
            self.assertEqual((panels[0]["x"], panels[0]["y"], panels[0]["w"], panels[0]["h"]), (20, 20, 300, 220))
            self.assertEqual(panels[5]["x"], 680)
            a = sb.crop(img, panels[0], Path(tmp) / "p1.png")
            b = sb.crop(img, panels[1], Path(tmp) / "p2.png")
            comp = sb.compose_segment([a, b], ["Panel 1", "Panel 2"], Path(tmp) / "seg.png")
            self.assertLess(comp["aspect"], 2.5)
        tpl = "rules\n\nScript:\n<script>\n"
        script = {"characters": [{"id": 1}], "clips": [
            {"id": 1, "description": "x Dialogue(Character[1]): 'Hello there.'"},
            {"id": 2, "description": "y Dialogue(Character[1]): 'I haven't seen it.' 'Go.'"}]}
        p = sb.segment_prompt(tpl, script, [2])
        self.assertTrue(p.startswith("rules\n\nScript:\n{"))
        self.assertEqual(json.loads(p.split("Script:\n")[1])["clips"][0]["id"], 2)
        self.assertEqual(sb.dialogue_words(script, [1, 2]), 7)  # Hello there / I haven't seen it / Go
        with self.assertRaises(ValueError):
            sb.segment_prompt(tpl, script, [2, 1])


class JudgeTest(unittest.TestCase):
    def test_extract_json_variants(self):
        self.assertEqual(judge.extract_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(judge.extract_json('结论如下 {"a": "x}y", "b": {"c": 2}} 完'), {"a": "x}y", "b": {"c": 2}})
        with self.assertRaises(ValueError):
            judge.extract_json("no json here")

    def test_summaries(self):
        obj = {"facts": [{"id": "F1", "status": "pass", "evidence": [1.0]},
                         {"id": "F2", "status": "FAIL", "evidence": ["2.5s"]}],
               "items": [{"name": "人物与画风", "score": "1"}, {"name": "动作完成", "score": 0.5},
                         {"name": "画面完整性", "score": "UNKNOWN"}]}
        s = judge.summarize_segment(obj, ["F1", "F2", "F3"], [1.0, 2.5])
        self.assertEqual(s["q"], 0.75)
        self.assertTrue(s["fact_fail"])
        self.assertEqual(s["facts"]["F3"]["status"], "MISSING")
        self.assertEqual(s["fact_unknown"], 1)
        self.assertEqual(s["items"]["unknown"], ["画面完整性"])
        self.assertEqual(s["located_ratio"], 1.0)
        e = judge.summarize_seam({"items": [{"name": "人物及服饰延续", "score": 0},
                                            {"name": "空间与转场逻辑", "score": "NA"}]}, [0.1])
        self.assertEqual(e["e"], 0.0)
        self.assertEqual(e["items"]["missing"], ["动作和物品状态"])
        self.assertEqual(judge.summarize_pair({"overall": "Y", "dims": {"剧情忠实": "平"}})["dims"]["整片连贯"], "INVALID")

    def test_cache_and_log(self):
        calls = []

        def fake(messages, **kw):
            calls.append(kw)
            return {"model": "fake", "usage": {"total_tokens": 7},
                    "choices": [{"message": {"content": '{"items": []}'}}]}
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "a.jpg"
            ff("-f", "lavfi", "-i", "color=red:s=32x32", "-frames:v", "1", str(img))
            j = judge.Judge(cache_dir=Path(tmp) / "c", call_log=Path(tmp) / "log.jsonl", transport=fake)
            msgs = [{"role": "user", "content": [{"type": "text", "text": "q"}, judge._image(img)]}]
            r1 = j.ask(msgs, "t")
            r2 = j.ask(msgs, "t")
            self.assertFalse(r1["cached"])
            self.assertTrue(r2["cached"])
            self.assertEqual(len(calls), 1)
            self.assertEqual(len((Path(tmp) / "log.jsonl").read_text().splitlines()), 1)
            ff("-f", "lavfi", "-i", "color=blue:s=32x32", "-frames:v", "1", str(img))
            msgs2 = [{"role": "user", "content": [{"type": "text", "text": "q"}, judge._image(img)]}]
            self.assertNotEqual(j.key(msgs, "t"), j.key(msgs2, "t"))
            self.assertNotIn("base64", json.dumps(json.loads(next((Path(tmp) / "c").glob("*.json")).read_text())))


class EmbedTest(unittest.TestCase):
    def test_cached_vectors_and_cosine(self):
        sent = []

        def fake(inputs):
            sent.append(len(inputs))
            return {"data": [{"embedding": [1.0, float(k)]} for k in range(len(inputs))], "usage": {"total_tokens": 1}}
        with tempfile.TemporaryDirectory() as tmp:
            e = embed.Embedder(Path(tmp) / "c", Path(tmp) / "log.jsonl", batch=2, transport=fake)
            v1 = e.vectors([{"text": "a"}, {"text": "b"}, {"text": "c"}])
            v2 = e.vectors([{"text": "b"}])
            self.assertEqual(sent, [2, 1])
            self.assertEqual(v2[0], v1[1])
        self.assertAlmostEqual(embed.cosine([1, 0], [0, 1]), 0.0)


if __name__ == "__main__":
    unittest.main()


class AggregateTest(unittest.TestCase):
    def test_unknown_never_counts_as_pass(self):
        self.assertEqual(judge.majority(["PASS", "UNKNOWN", "PASS"]), "PASS")
        self.assertEqual(judge.majority(["PASS", "UNKNOWN", "UNKNOWN"]), "UNRESOLVED")
        self.assertEqual(judge.majority(["PASS", "FAIL"]), "UNRESOLVED")
        self.assertEqual(judge.majority(["FAIL", "FAIL", "PASS"]), "FAIL")
        s = lambda q, st: {"q": q, "facts": {"F1": {"status": st}}}
        agg = judge.aggregate_segment([s(1.0, "UNKNOWN"), s(0.5, "UNKNOWN"), s(1.0, "PASS")], ["F1"])
        self.assertTrue(agg["pending"])
        self.assertFalse(agg["fact_fail"])
        self.assertEqual(agg["q"], 0.8333)
        agg = judge.aggregate_segment([s(1.0, "FAIL"), s(0.5, "FAIL"), s(1.0, "UNKNOWN")], ["F1"])
        self.assertTrue(agg["fact_fail"])
        self.assertFalse(agg["pending"])
        self.assertTrue(judge.aggregate_seam([{"e": None}, {"e": None}, {"e": 1.0}])["pending"])
        self.assertEqual(judge.aggregate_seam([{"e": 0.5}, {"e": 1.0}, {"e": None}])["e"], 0.75)


class EscalationTest(unittest.TestCase):
    def test_escalation_only_for_unresolved(self):
        s = lambda q, st: {"q": q, "facts": {"F1": {"status": st}}}
        main = [s(1.0, "UNKNOWN"), s(1.0, "PASS"), s(1.0, "UNKNOWN")]
        a = judge.aggregate_with_escalation(main, [s(0.0, "PASS"), s(0.0, "PASS")], ["F1"])
        self.assertTrue(a["escalated"])
        self.assertFalse(a["pending"])
        self.assertEqual(a["q"], 1.0)                        # q from main samples only
        a = judge.aggregate_with_escalation(main, [s(0.0, "UNKNOWN"), s(0.0, "PASS")], ["F1"])
        self.assertTrue(a["pending"])                        # 3 PASS of 5 -> PASS? no: 2 PASS of 5
        resolved = [s(1.0, "PASS")] * 3
        a = judge.aggregate_with_escalation(resolved, [s(0.0, "FAIL")] * 2, ["F1"])
        self.assertFalse(a["escalated"])
        self.assertEqual(a["facts"]["F1"]["status"], "PASS")
