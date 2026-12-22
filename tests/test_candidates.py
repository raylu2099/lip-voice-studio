"""Candidate routing must fail closed even without MLX or downloaded weights."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class OfflineCandidates(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.ref = self.root / "reference.wav"
        self.ref.write_bytes(b"fixture")
        self.out = self.root / "result.wav"
        self.task = self.root / "task.json"
        self.task.write_text(json.dumps({
            "ref": str(self.ref), "ref_text": "参考",
            "jobs": [{"text": "三百二十七", "seed": 42, "out": str(self.out)}],
        }))

    def invoke(self, candidate):
        path = Path(__file__).resolve().parents[1] / "backends/mlx_candidate.py"
        result = subprocess.run(
            [sys.executable, "-S", path, self.task], capture_output=True, text=True,
            env=dict(os.environ, LIP_VOICE_CANDIDATE=candidate, LIP_VOICE_CACHE=str(self.root)),
            timeout=10,
        )
        self.assertNotEqual(result.returncode, 0)
        return result.stderr

    def test_unknown_candidate_never_falls_back(self):
        self.assertIn("set LIP_VOICE_CANDIDATE", self.invoke("unregistered"))
        self.assertFalse(self.out.exists())

    def test_missing_cache_never_launches_inference(self):
        for name in ["ming", "vox"]:
            self.assertIn("missing local candidate weights", self.invoke(name))
        self.assertFalse(self.out.exists())

    def test_existing_output_is_preserved(self):
        self.out.write_bytes(b"existing")
        self.assertIn("unique, new absolute WAV", self.invoke("vox"))
        self.assertEqual(self.out.read_bytes(), b"existing")
