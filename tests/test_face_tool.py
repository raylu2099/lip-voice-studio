"""Colour transplant and crop paste-back keep the frame size. Needs NumPy and OpenCV
(installed in CI); skipped otherwise. MediaPipe is not needed: landmarks are synthetic."""
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    import cv2  # noqa: F401
except ImportError:  # pragma: no cover
    np = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def planes(w, h, y=120, u=110, v=150):
    return [np.full((h, w), y, np.uint8), np.full((h // 2, w // 2), u, np.uint8), np.full((h // 2, w // 2), v, np.uint8)]


def landmarks(w, h):
    """478 points on an ellipse 'face' in the middle; the indices used by the tool are placed sensibly."""
    from lvs import face_tool as F
    cx, cy, rx, ry = w / 2, h / 2, w * .18, h * .22
    p = np.zeros((478, 2), np.float32)
    p[:] = [cx, cy]
    for k, i in enumerate(F.OVAL):
        a = 2 * np.pi * k / len(F.OVAL) - np.pi / 2
        p[i] = [cx + rx * np.cos(a), cy + ry * np.sin(a)]
    for k, i in enumerate(F.LIPS):
        a = 2 * np.pi * k / len(F.LIPS)
        p[i] = [cx + rx * .35 * np.cos(a), cy + ry * .45 + ry * .1 * np.sin(a)]
    p[2] = [cx, cy + ry * .15]   # under the nose
    p[9] = [cx, cy - ry * .6]    # forehead
    return p


@unittest.skipIf(np is None, "numpy/opencv not installed")
class Transplant(unittest.TestCase):
    def test_restorer_keeps_size_and_upper_face(self):
        from lvs import face_tool as F
        for w, h in ((1080, 1920), (640, 360)):
            src = planes(w, h)
            gen = planes(w, h, y=112)  # slightly darker render, as LatentSync makes it
            out = F.Restorer(w, h).frame(src, gen, landmarks(w, h))
            self.assertEqual([c.shape for c in out], [c.shape for c in src])
            self.assertEqual(out[0][: h // 4].tolist(), src[0][: h // 4].tolist())  # above the face untouched
            self.assertLess(abs(float(out[0][int(h * .66), w // 2]) - 120), 2)  # colour matched to source

    def test_place_puts_crop_back_at_full_size(self):
        from lvs import face_tool as F
        w, h = 1920, 1080
        src = planes(w, h)
        gen = planes(w, h, y=60)
        crop = [800, 200, 960, 540]
        out = F.place(src, gen, crop)
        self.assertEqual(out[0].shape, (h, w))
        self.assertEqual(int(out[0][300, 900]), 60)
        self.assertEqual(int(out[0][100, 100]), 120)
        self.assertEqual(out[1].shape, (h // 2, w // 2))


if __name__ == "__main__":
    unittest.main()
