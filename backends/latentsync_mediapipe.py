"""Opt-in MediaPipe face alignment for a clean, separate LatentSync checkout."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

PATCHED_DETECTOR = """
import os
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
import numpy as np
import torch

# MediaPipe 468-point mesh. Left/right refer to the image, not the subject.
GROUPS = (
    (70, 63, 105, 66, 107, 55, 65, 52, 53, 46),
    (336, 296, 334, 293, 300, 285, 295, 282, 283, 276),
    (1, 2, 4, 5, 6, 19, 94, 168, 197, 195, 98, 327, 48, 278, 45, 275, 51, 281),
)


class FaceDetector:
    def __init__(self, device="cuda"):
        path = os.environ.get("LATENTSYNC_MP_MODEL")
        if not path or not os.path.isfile(path):
            raise RuntimeError("Set LATENTSYNC_MP_MODEL to the official Face Landmarker task")
        self.landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=path),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
            )
        )

    def __call__(self, frame, threshold=0.5):
        if isinstance(frame, torch.Tensor):
            frame = frame.cpu().numpy()
        if frame.shape[0] == 3 and frame.shape[-1] != 3:
            frame = np.transpose(frame, (1, 2, 0))
        image = np.ascontiguousarray(frame.astype(np.uint8))
        height, width = image.shape[:2]
        result = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=image))
        if not result.face_landmarks:
            return None, None
        points = np.array([(p.x * width, p.y * height) for p in result.face_landmarks[0]])
        x1, y1 = points.min(axis=0)
        x2, y2 = points.max(axis=0)
        w, h = x2 - x1, y2 - y1
        if w < 50 or h < 80 or not 0.2 <= w / h <= 1.5:
            return None, None
        box = (max(0, int(x1)), max(0, int(y1)), min(width, int(x2)), min(height, int(y2)))
        centers = np.array([points[list(group)].mean(axis=0) for group in GROUPS])
        return box, centers
""".lstrip()


def patch(checkout: Path) -> None:
    files = checkout.resolve() / "latentsync" / "utils"
    detector = files / "face_detector.py"
    processor = files / "image_processor.py"
    source = detector.read_text(encoding="utf-8")
    before = processor.read_text(encoding="utf-8")
    if "from insightface.app import FaceAnalysis" not in source:
        raise ValueError("expected an unmodified LatentSync InsightFace detector")
    sig = "bbox, landmark_2d_106 = self.face_detector(image)"
    if before.count(sig) != 1:
        raise ValueError("image processor does not match the pinned upstream version")
    intermediate = before.replace(sig, "bbox, centers = self.face_detector(image)")
    after, hits = re.subn(
        r"(?m)^        pt_left_eye = np\.mean[^\n]+\n"
        r"        pt_right_eye = np\.mean[^\n]+\n"
        r"        pt_nose = np\.mean[^\n]+\n\n"
        r"        landmarks3 = np\.round\(\[pt_left_eye, pt_right_eye, pt_nose\]\)",
        "        landmarks3 = np.round(centers)",
        intermediate,
    )
    if hits != 1:
        raise ValueError("alignment block does not match the pinned upstream version")
    compile(PATCHED_DETECTOR, str(detector), "exec")
    compile(after, str(processor), "exec")
    detector.write_text(PATCHED_DETECTOR, encoding="utf-8")
    processor.write_text(after, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="clean and disposable upstream checkout")
    args = parser.parse_args()
    try:
        patch(args.checkout)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"MediaPipe patch: {exc}\n")
    print("MediaPipe patch applied to two upstream files")


if __name__ == "__main__":
    main()
