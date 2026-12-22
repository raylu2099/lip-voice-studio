"""Pure decisions for the video stages (standard library only, unit-tested in CI):
when to crop a small face before lip sync, whether a face check passes, and
whether the finished shot is no worse than the source footage."""
from __future__ import annotations

# Quality gate against the *source footage*, not against an earlier render.
# Colour differences are CIE Lab (L 0–100) averaged over sampled frames.
QC = {
    "skin": (1.0, 1.0, 1.0),        # cheeks and forehead: L, a, b
    "chin": (3.0, 2.0, 2.0),        # the lip-sync model may darken the chin slightly
    "background": 0.6,              # top strip of the frame, any Lab channel
    "frame_slack": 5,               # frame-count difference allowed
    "mouth_sharpness_ratio": 0.3,   # rendered / source mouth Laplacian std; below = blurred mouth
    "mouth_sharpness_warn": 0.5,
    "mouth_motion": 0.8,            # std of lip opening, % of face width; below = mouth barely moves
}


def crop_box(box, width, height, share=0.3, fill=0.37):
    """Face box [x0, y0, x1, y1] -> crop [x, y, w, h] (even numbers) to enlarge before
    lip sync, or None when the face is already big enough to send the whole frame.

    A face narrower than ``share`` of the frame is cropped so it fills about
    ``fill`` of the crop width; the crop keeps the frame's aspect ratio and sits
    slightly above the face centre so chin and shoulders stay in. The crop is
    later scaled up to the frame size for the model and scaled back to paste."""
    even = lambda v: int(v) // 2 * 2
    fw = box[2] - box[0]
    if fw <= 0 or fw >= share * width:
        return None
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    cw = even(min(width, max(fw / fill, 0.5 * width)))
    ch = even(min(height, cw * height / width))
    cw = even(ch * width / height)
    x = even(min(width - cw, max(0, cx - cw / 2)))
    y = even(min(height - ch, max(0, cy - ch * 0.46)))
    return [x, y, cw, ch]


def lip_model_sees_face(box) -> bool:
    """Whether the lip-sync model's own face locator will accept this landmark box.
    Mirrors backends/latentsync_mediapipe.py, which drops faces narrower than 50 px,
    shorter than 80 px or with a width/height ratio outside 0.2-1.5. The face check
    applies the same rule, so a frame the model would reject stops the run before any
    GPU time is spent instead of failing on the GPU with "Face not detected"."""
    w, h = box[2] - box[0], box[3] - box[1]
    return w >= 50 and h >= 80 and 0.2 <= w / h <= 1.5


def face_check_verdict(report: dict) -> str | None:
    """None when every frame has a face, otherwise the reason to refuse."""
    if not report.get("n"):
        return "no frames could be read from the video"
    if report.get("bad"):
        return (f"no face found in {report['bad']} of {report['n']} frames; the lip-sync model "
                "would fail or glitch there. Use a shot where the face is visible in every frame")
    return None


def judge(m: dict, limits: dict = QC) -> tuple[list[str], list[str]]:
    """QC metrics (from face_tool qc) -> (failures, warnings)."""
    bad, warn = [], []
    for region, diff in m["skin"].items():
        lim = limits["chin"] if region == "chin" else limits["skin"]
        if any(abs(v) > l for v, l in zip(diff, lim)):
            bad.append(f"{region} colour differs from the source by {diff} (L, a, b; limit {lim})")
    if max(map(abs, m["background"])) > limits["background"]:
        bad.append(f"background colour changed by {m['background']}")
    src, out = m["frames"]
    if abs(src - out) > limits["frame_slack"]:
        bad.append(f"frame count differs: source {src}, result {out} (truncated render?)")
    if m["missing_face"]:
        bad.append(f"face not found in {m['missing_face']} sampled frames of the result")
    ratio = m["mouth_sharpness"] / max(m["source_mouth_sharpness"], 1e-6)
    if ratio < limits["mouth_sharpness_ratio"]:
        bad.append(f"mouth is much blurrier than the source ({ratio:.2f} of its sharpness)")
    elif ratio < limits["mouth_sharpness_warn"]:
        warn.append(f"mouth is softer than the source ({ratio:.2f} of its sharpness)")
    if m["mouth_motion"] < limits["mouth_motion"]:
        bad.append(f"mouth barely moves (motion {m['mouth_motion']}, need {limits['mouth_motion']})")
    return bad, warn
