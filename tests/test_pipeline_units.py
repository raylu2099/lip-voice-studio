"""Unit tests for the pure pipeline pieces (standard library only)."""
from array import array
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lvs import audio, rules, text as T  # noqa: E402
from lvs.voice import score  # noqa: E402


class Segmenting(unittest.TestCase):
    def test_paragraphs_never_merge_and_sentences_pack(self):
        segs = T.segments("第一句。第二句。\n\n第三段。")
        self.assertEqual([s["text"] for s in segs], ["第一句。第二句。", "第三段。"])
        self.assertEqual([s["para"] for s in segs], [True, True])

    def test_long_text_is_split_at_sentence_ends(self):
        body = "这是一个比较长的句子用来测试分段。" * 6
        segs = T.segments(body, max_chars=40)
        self.assertGreater(len(segs), 1)
        self.assertTrue(all(len(s["text"]) <= 40 for s in segs))
        self.assertTrue(all(s["text"].endswith("。") for s in segs))
        self.assertEqual("".join(s["text"] for s in segs), body)

    def test_overlong_sentence_cut_at_commas(self):
        sent = "，".join(["一二三四五六七八九十"] * 8) + "。"
        segs = T.segments(sent, max_chars=30)
        self.assertGreater(len(segs), 1)
        self.assertTrue(all(len(s["text"]) <= 30 for s in segs))

    def test_english(self):
        segs = T.segments("Hello there. This is a test.\n\nNew paragraph.", max_chars=64)
        self.assertEqual([s["text"] for s in segs], ["Hello there. This is a test.", "New paragraph."])

    def test_pause_plan(self):
        said, need = T.plan("你好，世界。再见")
        self.assertEqual(said, "你好，世界。再见")
        self.assertEqual(need, [[2, 0.25], [4, 0.5]])
        said, need = T.plan("一<#0.8#>二")
        self.assertIn("，", said)
        self.assertEqual(need, [[1, 0.8]])


class Reading(unittest.TestCase):
    def test_numbers_are_spoken(self):
        self.assertEqual(T.spoken("2026年增长3.5%，卖了2个，共1203台。"),
                         "二零二六年增长百分之三点五，卖了两个，共一千二百零三台。")
        self.assertEqual(T.spoken("36"), "36")  # not Chinese: left to the model
        self.assertEqual(T.spoken("36", cjk=True), "三十六")

    def test_say_replacement(self):
        self.assertEqual(T.spoken("重庆", {"重庆": "崇庆"}), "崇庆")


class Comparing(unittest.TestCase):
    def check(self, script, heard, pinyin=None):
        diffs, _, sim = T.compare(T.tokens(script), T.tokens(heard, cjk=T.is_cjk(script)), pinyin)
        return T.failing(diffs), diffs, sim

    def test_exact(self):
        bad, _, sim = self.check("现在开始。", "现在开始")
        self.assertEqual((bad, sim), ([], 1.0))

    def test_wrong_number_fails(self):
        bad, _, _ = self.check("增长3%。", "增长8%。")
        self.assertTrue(bad)

    def test_arabic_digits_in_transcript(self):
        bad, _, _ = self.check("一共36个。", "一共36个")
        self.assertEqual(bad, [])

    def test_homophones_pass_with_pinyin(self):
        table = {"在": "zai", "再": "zai", "说": "shuo", "一": "yi", "遍": "bian"}
        bad, _, _ = self.check("再说一遍", "在说一遍", table)
        self.assertEqual(bad, [])
        bad, _, _ = self.check("再说一遍", "在说一遍")
        self.assertTrue(bad)

    def test_missing_word_fails(self):
        bad, _, sim = self.check("我们明天出发。", "我们出发。")
        self.assertTrue(bad)
        self.assertLess(sim, 1)

    def test_number_split_over_transcript_words(self):
        words = [{"w": x, "s": i * .2, "e": i * .2 + .2} for i, x in
                 enumerate(["大家好,", "20", "26", "年,", "提", "升", "了", "35", "%。"])]
        heard, spans = T.heard_tokens(words)
        self.assertEqual(len(heard), len(spans))
        diffs, _, sim = T.compare(T.tokens("大家好，2026年，提升了35%。"), heard)
        self.assertEqual((diffs, sim), ([], 1.0))

    def test_english_case_insensitive(self):
        bad, _, _ = self.check("Hello World.", "hello world")
        self.assertEqual(bad, [])


def tone(seconds, rate=16000, freq=220, amp=8000):
    return array("h", (int(amp * math.sin(2 * math.pi * freq * i / rate)) for i in range(int(seconds * rate))))


def hush(seconds, rate=16000):
    return array("h", bytes(2 * int(seconds * rate)))


class Pauses(unittest.TestCase):
    def test_existing_pause_is_lengthened_and_stray_reported(self):
        rate = 16000
        s = tone(0.6) + hush(0.15) + tone(0.6) + hush(0.5) + tone(0.6)
        bounds = [{"after": 1, "need": 0.5, "end": 0.6, "start": 0.75}]
        add, stray = audio.place_pauses(s, rate, bounds)
        self.assertEqual(len(add), 1)
        self.assertAlmostEqual(add[0][1], 0.35, delta=0.05)
        self.assertEqual(len(stray), 1)
        self.assertAlmostEqual(stray[0]["seconds"], 0.5, delta=0.05)

    def test_insert_and_join_lengths(self):
        rate = 16000
        s = tone(1.0)
        out = audio.insert_silence(s, rate, [(0.5, 0.25)])
        self.assertEqual(len(out), len(s) + int(0.25 * rate))
        joined = audio.join([s, s], [0.5], rate)
        self.assertEqual(len(joined), 2 * len(s) + int(0.5 * rate))

    def test_retake_score(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d) / "t.wav"
            audio.write(wav, 16000, tone(1.0))
            ok = score("现在开始。", [], {"text": "现在开始"}, wav, min_sim=0.95, stray_max=0.8)
            bad = score("现在开始。", [], {"text": "现在开"}, wav, min_sim=0.95, stray_max=0.8)
        self.assertTrue(ok["ok"])
        self.assertFalse(bad["ok"])
        self.assertTrue(bad["errors"])


GOOD = {"skin": {"left_cheek": [0.3, 0.1, 0.0], "right_cheek": [-0.2, 0, 0], "forehead": [0, 0, 0],
                 "chin": [-2.3, 0.5, 0.2]},
        "background": [0.05, 0, 0], "frames": [100, 101], "missing_face": 0,
        "mouth_sharpness": 4.3, "source_mouth_sharpness": 10.0, "mouth_motion": 1.8}


class QualityGate(unittest.TestCase):
    def test_benchmark_like_numbers_pass(self):
        bad, warn = rules.judge(GOOD)
        self.assertEqual(bad, [])
        self.assertEqual(len(warn), 1)  # softer mouth is only a warning

    def failures(self, **change):
        m = {**GOOD, **change}
        return rules.judge(m)[0]

    def test_each_threshold(self):
        self.assertTrue(self.failures(skin={**GOOD["skin"], "left_cheek": [1.2, 0, 0]}))
        self.assertTrue(self.failures(skin={**GOOD["skin"], "chin": [-3.2, 0, 0]}))
        self.assertFalse(self.failures(skin={**GOOD["skin"], "chin": [-2.9, 0, 0]}))
        self.assertTrue(self.failures(background=[0.7, 0, 0]))
        self.assertTrue(self.failures(frames=[100, 80]))
        self.assertTrue(self.failures(missing_face=2))
        self.assertTrue(self.failures(mouth_sharpness=2.0))
        self.assertTrue(self.failures(mouth_motion=0.5))


class FaceDecisions(unittest.TestCase):
    def test_large_face_not_cropped(self):
        self.assertIsNone(rules.crop_box([300, 500, 800, 1100], 1080, 1920))

    def test_small_face_crop_keeps_aspect_and_bounds(self):
        x, y, w, h = rules.crop_box([900, 300, 1060, 500], 1920, 1080)
        self.assertEqual((w % 2, h % 2, x % 2, y % 2), (0, 0, 0, 0))
        self.assertAlmostEqual(w / h, 1920 / 1080, delta=0.02)
        self.assertTrue(0 <= x and x + w <= 1920 and 0 <= y and y + h <= 1080)
        self.assertTrue(x <= 900 and 1060 <= x + w)

    def test_lip_model_sees_face(self):
        # same limits as the MediaPipe locator patched into LatentSync
        self.assertTrue(rules.lip_model_sees_face([100, 100, 300, 350]))
        self.assertFalse(rules.lip_model_sees_face([100, 100, 140, 300]))   # 40 px wide
        self.assertFalse(rules.lip_model_sees_face([100, 100, 200, 170]))   # 70 px tall
        self.assertFalse(rules.lip_model_sees_face([100, 100, 400, 180]))   # far too wide for its height

    def test_face_check_verdict(self):
        self.assertIsNone(rules.face_check_verdict({"n": 50, "bad": 0}))
        self.assertIn("2 of 50", rules.face_check_verdict({"n": 50, "bad": 2}))
        self.assertTrue(rules.face_check_verdict({"n": 0, "bad": 0}))


if __name__ == "__main__":
    unittest.main()
