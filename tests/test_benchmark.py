import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import benchmark as bench
import studio


class PairedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.audio = cls.root / "speech.wav"
        cls.video = cls.root / "base.mp4"
        cls.rendered = cls.root / "changed.mp4"
        cls.text = cls.root / "target.txt"
        cls.text.write_text("甲不买36台。", encoding="utf-8")
        studio.ff("-f", "lavfi", "-i", "sine=frequency=630:duration=0.6",
                  "-ar", "16000", cls.audio)
        studio.ff("-f", "lavfi", "-i", "color=blue:size=128x128:rate=25:duration=0.6",
                  "-c:v", "libx264", cls.video)
        studio.ff("-i", cls.video, "-i", cls.audio, "-vf", "hue=s=0", "-c:v", "libx264",
                  "-c:a", "aac", "-metadata", "title=CandidateName", cls.rendered)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.out = self.root / self._testMethodName

    def plan(self, track="voice"):
        if track == "voice":
            inputs = dict(reference=str(self.audio), reference_text=str(self.text), text=str(self.text))
            output = self.audio
        else:
            inputs = dict(video=str(self.video), audio=str(self.audio))
            output = self.rendered
        run = dict(input_sha256=bench.fingerprint(track, inputs, 42), output=str(output),
                   output_sha256=bench.sha(output), wall_s=3, heard=self.text.read_text())
        names = ["CandidateName", "SecondName"]
        configs = {n: dict(weights=n, settings="stock", machine="cpu", clock="CLI") for n in names}
        case = dict(id="one", seed=42, inputs=inputs, scene="front", held_out=False,
                    expected=self.text.read_text(), runs={n: copy.deepcopy(run) for n in names})
        return dict(track=track, configs=configs, cases=[case])

    def vote(self, name):
        b = bench.read(self.out / "blind/ballot.json")
        b["reviewer"] = name
        for pair in b["pairs"].values():
            for row in pair.values():
                row.update({k: True for k in bench.AXES[b["track"]]})
                row.update(transcript=self.text.read_text(), notes="checked")
        return b

    def test_complete_transcript_preserves_negations_names_and_decimal(self):
        for bad in ("甲买36台", "乙不买36台", "甲不买3.6台", "甲不买36", "甲不买36台台"):
            self.assertFalse(bench.transcript(self.text.read_text(), bad)["exact"])
        self.assertTrue(bench.transcript("甲，乙。", "甲 乙")["exact"])
        self.assertFalse(bench.transcript("", "")["exact"])

    def test_quiet_includes_head_internal_and_tail(self):
        quiet, sound = [0]*1920, [900]*320
        self.assertEqual(bench.quiet(quiet+sound+quiet+sound+quiet),
                         [[0, 120], [140, 260], [280, 400]])
        self.assertEqual(bench.quiet([0]*1919), [])

    def test_run_receipts_must_match(self):
        for key, value in (("input_sha256", {}), ("output_sha256", "wrong"), ("wall_s", 0)):
            p = self.plan()
            p["cases"][0]["runs"]["CandidateName"][key] = value
            with self.assertRaises(ValueError):
                bench.prepare(p, self.root / key)

    def test_requires_two_complete_ballots_and_unchanged_media(self):
        bench.prepare(self.plan(), self.out)
        first, second = self.vote("r1"), self.vote("r2")
        self.assertIsNone(bench.score(self.out, [first])["totals"]["SecondName"]["usable"])
        with self.assertRaisesRegex(ValueError, "repeated"):
            bench.score(self.out, [first, first])
        second["pairs"].clear()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            bench.score(self.out, [first, second])
        with self.assertRaises(FileExistsError):
            bench.prepare(self.plan(), self.out)
        next((self.out / "blind").glob("*-A.wav")).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "changed"):
            bench.score(self.out, [])

    def test_failed_time_included_and_missing_words_disqualify(self):
        plan = self.plan()
        case = copy.deepcopy(plan["cases"][0])
        case.update(id="two", seed=2027)
        for run in case["runs"].values():
            run["input_sha256"]["seed"] = 2027
        bad = case["runs"]["SecondName"]
        bad.pop("output")
        bad.update(failure="timeout", wall_s=9)
        plan["cases"].append(case)
        bench.prepare(plan, self.out)
        first, second = self.vote("r1"), self.vote("r2")
        summary = bench.score(self.out, [first, second])
        self.assertIsNone(summary["winner"])
        self.assertEqual(summary["totals"]["SecondName"]["failed"], 1)
        self.assertAlmostEqual(summary["totals"]["SecondName"]["seconds_per_usable_minute"], 1200)
        for pair in second["pairs"].values():
            for row in pair.values():
                row["transcript"] = "甲买36台"
        summary = bench.score(self.out, [first, second])
        for t in summary["totals"].values():
            self.assertEqual(t["passed"]["complete"], 0)
            self.assertIsNone(t["seconds_per_usable_minute"])

    def test_blind_lip_export_and_missing_scene(self):
        bench.prepare(self.plan("lip"), self.out)
        for p in (self.out / "blind").iterdir():
            self.assertNotIn(b"CandidateName", p.read_bytes())
        report = bench.score(self.out, [self.vote("r1"), self.vote("r2")])
        self.assertIsNone(report["winner"])
        self.assertEqual(report["totals"]["SecondName"]["usable"], 1)

    def test_wrong_audio_rejected_before_replacement(self):
        wrong = self.root / "wrong.wav"
        studio.ff("-f", "lavfi", "-i", "sine=frequency=330:duration=0.6", "-ar", "16000", wrong)
        plan = self.plan("lip")
        case = plan["cases"][0]
        case["inputs"]["audio"] = str(wrong)
        for r in case["runs"].values():
            r["input_sha256"]["audio"] = bench.sha(wrong)
        with self.assertRaisesRegex(ValueError, "audio mismatch"):
            bench.prepare(plan, self.out)

    def test_muse_adapter_handles_unsafe_names_and_missing_render(self):
        root = self.root / "checkout with spaces"
        (root / "scripts").mkdir(parents=True)
        weights = root / "models/musetalkV15"
        weights.mkdir(parents=True)
        for name in ("unet.pth", "musetalk.json"):
            (weights / name).write_bytes(b"fixture")
        worker = root / "scripts/inference.py"
        worker.write_text("""
import json, re, shutil, sys
from pathlib import Path
def arg(k): return sys.argv[sys.argv.index(k)+1]
assert arg('--version') == 'v15' and '--use_float16' in sys.argv
j = json.loads(Path(arg('--inference_config')).read_text())['shot']
assert all(re.fullmatch(r'[/A-Za-z0-9_.-]+', s) for s in j.values())
folder = Path(arg('--result_dir'))/'v15'
folder.mkdir(parents=True)
shutil.copyfile(j['video_path'], folder/j['result_name'])
""")
        src = self.root / "clip ; stays local.mp4"
        src.write_bytes(self.rendered.read_bytes())
        task = self.root / "jobs.json"
        out = self.root / "adapter.mp4"
        def invoke():
            task.write_text(json.dumps([dict(id="shot", video=str(src), audio=str(self.audio), out=str(out))]))
            return subprocess.run([sys.executable, studio.ROOT / "backends/musetalk.py", task],
                                  env=dict(os.environ, MUSETALK_ROOT=str(root)), timeout=15,
                                  capture_output=True, text=True)
        result = invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(bench.sha(out), bench.sha(src))
        self.assertNotEqual(invoke().returncode, 0)
        # A decodable but short render must never reach studio's tpad filter.
        out = self.root / "truncated.mp4"
        src = self.root / "less-video.mp4"
        studio.ff("-i", self.rendered, "-vf", "trim=end_frame=14",
                  "-c:v", "libx264", "-c:a", "copy", src)
        self.assertIn("video truncated", invoke().stderr)
        self.assertFalse(out.exists())
        worker.write_text("print('no face')\n")
        out = self.root / "absent.mp4"
        self.assertIn("no output", invoke().stderr)
        self.assertFalse(out.exists())

    def test_missing_script_stays_pending_even_after_votes(self):
        plan = self.plan("lip")
        plan["cases"][0].pop("expected")
        bench.prepare(plan, self.out)
        report = bench.score(self.out, [self.vote("r1"), self.vote("r2")])
        self.assertFalse(report["scripts_complete"])
        self.assertIsNone(report["totals"]["SecondName"]["usable"])
        self.assertIsNone(report["winner"])

    def test_winner_requires_all_four_held_out_scenes_and_no_axis_regression(self):
        plan = self.plan("lip")
        template = plan["cases"].pop()
        for scene in sorted(bench.SCENES):
            case = copy.deepcopy(template)
            # Unique fixture bytes for plumbing tests only.
            clip = self.root / (scene + ".mp4")
            studio.ff("-i", self.video, "-metadata", "title=" + scene, "-c", "copy", clip)
            case.update(id=scene, scene=scene, held_out=True)
            case["inputs"]["video"] = str(clip)
            for run in case["runs"].values():
                run["input_sha256"]["video"] = bench.sha(clip)
            plan["cases"].append(case)
        bench.prepare(plan, self.out)
        a, b = self.vote("1"), self.vote("2")
        report = bench.score(self.out, [a, b])
        self.assertTrue(report["coverage_met"])
        self.assertIsNone(report["winner"])
        for label, pair in report["pairs"].items():
            for side, row in pair["sides"].items():
                if row["config"] == "CandidateName":
                    a["pairs"][label][side]["lip_sync"] = False
                else:
                    other = a["pairs"][label][side]
        self.assertEqual(bench.score(self.out, [a, b])["winner"], "SecondName")
        other["teeth"] = False
        self.assertIsNone(bench.score(self.out, [a, b])["winner"])

    def test_abstentions_never_become_release_votes(self):
        bench.prepare(self.plan(), self.out)
        votes = [self.vote("one"), self.vote("two")]
        label = next(iter(votes[0]["pairs"]))
        side = votes[0]["pairs"][label]["A"]
        side.update(complete=None, transcript="甲买36台")
        with self.assertRaisesRegex(ValueError, "boolean"):
            bench.score(self.out, votes)
        report = bench.score(self.out, votes, observations=True)
        row = report["pairs"][label]["sides"]["A"]
        self.assertEqual(row["observations"]["complete"], dict(yes=1, no=0, unknown=1))
        self.assertEqual(row["full_text_matches"], 1)
        self.assertIsNone(row["usable"])
        self.assertIsNone(report["winner"])
        for stats in report["totals"].values():
            self.assertIsNone(stats["passed"])
            self.assertIsNone(stats["seconds_per_usable_minute"])
        side["notes"] = ""
        with self.assertRaisesRegex(ValueError, "document"):
            bench.score(self.out, votes, observations=True)

    def test_decodable_one_frame_short_video_still_fails_review(self):
        # Real 3.1535 s speech returned with 78 frames instead of 79. Recreate
        # the timing using only generated fixtures. No tpad, looping or trimming.
        path = self.root / "turn-79-frames.mp4"
        speech = self.root / "digits.wav"
        output = self.root / "short.mp4"
        studio.ff("-f", "lavfi", "-i", "color=blue:size=128x128:rate=25:duration=3.16",
                  "-c:v", "libx264", path)
        studio.ff("-f", "lavfi", "-i", "sine=frequency=630:duration=3.1535:sample_rate=16000",
                  speech)
        studio.ff("-i", path, "-i", speech, "-vf", "trim=end_frame=78,hue=s=0",
                  "-c:v", "libx264", "-c:a", "aac", output)
        self.assertEqual(bench.geometry(output)[1], 78)
        self.assertAlmostEqual(studio.media(output, "audio"), 3.1535, delta=.01)
        plan = self.plan("lip")
        case = plan["cases"][0]
        case.update(scene="turn", inputs=dict(video=str(path), audio=str(speech)))
        for row in case["runs"].values():
            row.update(input_sha256=bench.fingerprint("lip", case["inputs"], None),
                       output=str(output), output_sha256=bench.sha(output))
        with self.assertRaisesRegex(ValueError, "review video truncated"):
            bench.prepare(plan, self.out)
        self.assertFalse((self.out / "blind").exists())
