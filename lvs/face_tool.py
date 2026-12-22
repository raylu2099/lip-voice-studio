#!/usr/bin/env python3
"""Face work that needs NumPy, OpenCV and MediaPipe. Runs as a subprocess of studio.py.

  face_tool.py check   VIDEO MODEL                      every frame must contain a face
  face_tool.py restore SOURCE RENDER OUT MODEL [--crop x,y,w,h]
  face_tool.py qc      SOURCE RESULT MODEL [--crop x,y,w,h]

MODEL is MediaPipe's face_landmarker.task, the same locator the patched
LatentSync uses in the cloud, so a shot that passes here is not rejected there.
Each command prints one JSON line.

restore keeps only the mouth and lower face from the render; every other pixel
is the untouched source. The lower face is shifted to the source's skin colour.
It works on YUV planes throughout: each decode to RGB and re-encode darkens the
whole picture a little, and the steps add up to a visibly darker face.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import cv2
import numpy as np

try:
    from lvs import rules
except ImportError:  # run as a script from the lvs folder
    import rules

LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
        148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
REGIONS = {"left_cheek": [50, 101, 205], "right_cheek": [280, 330, 425],
           "forehead": [9, 151, 108, 337], "chin": [152, 175, 199]}


def ycc(kr, kb):
    """RGB (0–1) to 8-bit limited-range YCbCr matrix."""
    y = np.array([kr, 1 - kr - kb, kb])
    return np.stack([219 * y, 224 * (np.array([0, 0, 1]) - y) / (2 * (1 - kb)),
                     224 * (np.array([1, 0, 0]) - y) / (2 * (1 - kr))])


M709, M601 = ycc(.2126, .0722), ycc(.299, .114)
OFF = np.array([16, 128, 128], np.float32)


# ---------------------------------------------------------------- video I/O
def probe(path):
    s = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,pix_fmt", "-of", "json", path]))["streams"][0]
    return s["width"], s["height"], s["r_frame_rate"], s["pix_fmt"]


def yuv_frames(path, w, h):
    p = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", "0:v:0", "-f", "rawvideo",
                          "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE)
    n = w * h * 3 // 2
    try:
        while len(b := p.stdout.read(n)) == n:
            a = np.frombuffer(b, np.uint8)
            yield (a[:w * h].reshape(h, w), a[w * h:w * h * 5 // 4].reshape(h // 2, w // 2),
                   a[w * h * 5 // 4:].reshape(h // 2, w // 2))
    finally:
        p.stdout.close()
        p.wait()


def to_rgb(planes):
    y, u, v = planes
    w = y.shape[1]
    return cv2.cvtColor(np.vstack([y, u.reshape(-1, w), v.reshape(-1, w)]), cv2.COLOR_YUV2RGB_I420)


# ---------------------------------------------------------------- landmarks
class Locator:
    """MediaPipe Face Landmarker in image mode; optional crop region is enlarged
    before detection (small faces) and points are mapped back to full frame."""

    def __init__(self, model, crop=None, scale_to=None):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        self.det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model), running_mode=vision.RunningMode.IMAGE,
            num_faces=1))
        self.crop, self.scale_to = crop, scale_to

    def __call__(self, rgb):
        x0 = y0 = 0
        img = rgb
        sx = sy = 1.0
        if self.crop:
            x0, y0, cw, ch = self.crop
            img = rgb[y0:y0 + ch, x0:x0 + cw]
            if self.scale_to:
                img = cv2.resize(img, self.scale_to, interpolation=cv2.INTER_LANCZOS4)
                sx, sy = cw / self.scale_to[0], ch / self.scale_to[1]
        h, w = img.shape[:2]
        r = self.det.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
        if not r.face_landmarks:
            return None
        return np.array([[p.x * w * sx + x0, p.y * h * sy + y0] for p in r.face_landmarks[0]], np.float32)


def check(video, model):
    w, h, _, _ = probe(video)
    loc = Locator(model)
    bad = n = 0
    boxes = []
    for f in yuv_frames(video, w, h):
        p = loc(to_rgb(f))
        if p is None or not rules.lip_model_sees_face([*p.min(0), *p.max(0)]):
            bad += 1
        else:
            boxes.append([*p.min(0), *p.max(0)])
        n += 1
    b = np.array(boxes) if boxes else np.zeros((1, 4))
    return {"bad": bad, "n": n, "width": w, "height": h,
            "box": [round(float(x)) for x in np.median(b, 0)],
            "lo": [round(float(x)) for x in b.min(0)], "hi": [round(float(x)) for x in b.max(0)]}


# ---------------------------------------------------------------- restore
def block(planes, x0, y0, x1, y1):
    """Region of a YUV 4:2:0 frame as an (h, w, 3) float array with chroma upsampled."""
    y, u, v = planes
    up = lambda c: cv2.resize(c[y0 // 2:y1 // 2, x0 // 2:x1 // 2], (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    return np.dstack([y[y0:y1, x0:x1], up(u), up(v)]).astype(np.float32)


def place(src_planes, gen_planes, crop):
    """Put a render made from an enlarged crop back at crop size into a copy of the source frame."""
    x0, y0, cw, ch = crop
    out = [c.copy() for c in src_planes]
    out[0][y0:y0 + ch, x0:x0 + cw] = cv2.resize(gen_planes[0], (cw, ch), interpolation=cv2.INTER_AREA)
    for i in (1, 2):
        out[i][y0 // 2:(y0 + ch) // 2, x0 // 2:(x0 + cw) // 2] = cv2.resize(
            gen_planes[i], (cw // 2, ch // 2), interpolation=cv2.INTER_AREA)
    return out


class Restorer:
    """Frame-by-frame lower-face transplant with skin colour matched to the source."""

    def __init__(self, width, height):
        self.W, self.H = width, height
        self.T = None
        self.ema = None
        self.matrix = None

    def frame(self, b, g, p):
        W, H = self.W, self.H
        fw = float(np.ptp(p[OVAL][:, 0]))
        lo, hi = p[OVAL].min(0), p[OVAL].max(0)
        x0, y0 = (np.maximum(lo - fw * .3, 0) // 2 * 2).astype(int)
        x1, y1 = (np.minimum(hi + fw * .4, [W, H]) // 2 * 2).astype(int)
        q = p - [x0, y0]
        G, A = block(g, x0, y0, x1, y1), block(b, x0, y0, x1, y1)
        h, w = A.shape[:2]
        if self.T is None:
            # Renders often carry no colour-matrix tag: try both, keep the one whose
            # forehead and above lines up with the source.
            cand = {}
            for name, M in (("bt709", M709), ("bt601", M601)):
                t = (M709 @ np.linalg.inv(M)).astype(np.float32)
                z = ((G - OFF) @ t.T + OFF - A)[:max(1, int(q[9, 1]))]
                cand[name] = (float(np.abs(z - np.median(z, (0, 1))).mean()), t)
            self.matrix = min(cand, key=lambda k: cand[k][0])
            self.T = cand[self.matrix][1]
        G = (G - OFF) @ self.T.T + OFF
        D = A - G
        # Reference pixels: away from the mouth, where render and source agree.
        ref = np.ones((h, w), np.uint8)
        c = q[LIPS].mean(0)
        cv2.fillPoly(ref, [((q[LIPS] - c) * [1.35, 1.8] + c).astype(np.int32)], 0)
        m = ((ref > 0) & (np.abs(cv2.GaussianBlur(D, (0, 0), max(fw * .01, .5))).max(2) < 14)).astype(np.float32)
        s = max(fw * .07, 1.0)
        k = cv2.GaussianBlur(m, (0, 0), s)
        S = cv2.GaussianBlur(D * m[..., None], (0, 0), s) / np.maximum(k, 1e-4)[..., None]
        cheek = np.zeros((h, w), np.uint8)
        cv2.fillPoly(cheek, [q[OVAL].astype(np.int32)], 1)
        z = m * cheek
        mean = (D * z[..., None]).sum((0, 1)) / max(z.sum(), 1)
        t = np.clip(k / .08, 0, 1)[..., None]
        S = S * t + mean * (1 - t)
        self.ema = S.mean((0, 1)) if self.ema is None else .7 * self.ema + .3 * S.mean((0, 1))
        S += self.ema - S.mean((0, 1))
        # Paste area: face below the nose, a little lower to follow an opening jaw.
        P = q[OVAL].copy()
        low = P[:, 1] > q[2, 1]
        P[low, 1] += fw * .07 * np.clip((P[low, 1] - q[2, 1]) / (fw * .4), 0, 1)
        a = np.zeros((h, w), np.float32)
        cv2.fillPoly(a, [P.astype(np.int32)], 1)
        a = cv2.GaussianBlur(a, (0, 0), max(fw * .02, .5))
        r = np.clip((np.arange(h, dtype=np.float32) - (q[2, 1] - fw * .06)) / (fw * .10), 0, 1)[:, None]
        a = a * (r * r * (3 - 2 * r))
        a[a < .004] = 0
        R = np.clip((G + S) * a[..., None] + A * (1 - a[..., None]), 0, 255)
        out = [c.copy() for c in b]
        hit = a > 0
        out[0][y0:y1, x0:x1][hit] = R[..., 0][hit].round().astype(np.uint8)
        small = cv2.resize(R, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        hs = cv2.resize(a, (w // 2, h // 2), interpolation=cv2.INTER_AREA) > 0
        for i in (1, 2):
            out[i][y0 // 2:y1 // 2, x0 // 2:x1 // 2][hs] = small[..., i][hs].round().astype(np.uint8)
        return out


def restore(source, render, out, model, crop=None):
    W, H, fps, fmt = probe(source)
    if fmt != "yuv420p":
        raise SystemExit(f"source must be yuv420p, got {fmt}")
    gw, gh, gfps, _ = probe(render)
    if gfps != fps:
        raise SystemExit(f"frame rate differs: source {fps}, render {gfps}")
    if not crop and (gw, gh) != (W, H):
        raise SystemExit(f"size differs: source {W}x{H}, render {gw}x{gh}")
    loc = Locator(model, crop, (gw, gh) if crop else None)
    rs = Restorer(W, H)
    enc = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}",
         "-r", fps, "-i", "-", "-i", render, "-map", "0:v", "-map", "1:a?",
         # Tag colour with setparams only: output options such as -colorspace make
         # FFmpeg convert once more and darken the whole frame.
         "-vf", "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709",
         "-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "copy", out],
        stdin=subprocess.PIPE)
    src = yuv_frames(source, W, H)
    last_b = last_p = None
    n = pad = 0
    for g in yuv_frames(render, gw, gh):
        b = next(src, None)
        if b is None:  # renders are often a frame or two longer; repeat the last source frame
            b, pad = last_b, pad + 1
            if pad > 5:
                raise SystemExit("render is much longer than the source; frames do not line up")
        if crop:
            g = place(b, g, crop)
        p = loc(to_rgb(b))
        p = last_p if p is None else p
        if p is None:
            raise SystemExit("no face in the first source frame")
        last_b, last_p = b, p
        for c in rs.frame(b, g, p):
            enc.stdin.write(c.tobytes())
        n += 1
    enc.stdin.close()
    if enc.wait() or not n:
        raise SystemExit("writing the restored video failed")
    return {"frames": n, "padded": pad, "matrix": rs.matrix, "width": W, "height": H}


# ---------------------------------------------------------------- QC
def count_frames(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                                   "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", path], text=True)
    return int(out.strip().strip(",") or 0)


def qc(source, result, model, crop=None, step=3):
    W, H, _, _ = probe(source)
    if probe(result)[:2] != (W, H):
        raise SystemExit("result size differs from the source")
    loc = Locator(model, crop, (W, H) if crop else None)
    frames = [count_frames(source), count_frames(result)]
    D, BG, OP, SR, SS = [], [], [], [], []
    miss = 0
    for i, (a, b) in enumerate(zip(yuv_frames(source, W, H), yuv_frames(result, W, H))):
        if i % step:
            continue
        x, y = to_rgb(a), to_rgb(b)
        P = [loc(x), loc(y)]
        if P[1] is None:
            miss += 1
            continue
        if P[0] is None:
            continue
        L = [cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB) for im in (x, y)]

        def at(lab, p, ids):
            return np.mean([lab[max(0, int(p[k][1]) - 5):int(p[k][1]) + 6,
                                max(0, int(p[k][0]) - 5):int(p[k][0]) + 6].reshape(-1, 3).mean(0) for k in ids], 0)
        D.append([at(L[1], P[1], v) - at(L[0], P[0], v) for v in REGIONS.values()])
        BG.append((L[1][:H // 8] - L[0][:H // 8]).mean((0, 1)))
        for p, im, acc in ((P[0], x, SS), (P[1], y, SR)):
            fw = float(np.ptp(p[:, 0]))
            cx, cy = p[[61, 291]].mean(0).astype(int)
            r = max(2, int(fw * .2))
            gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)[max(0, cy - r // 2):cy + r // 2, max(0, cx - r):cx + r]
            acc.append(cv2.Laplacian(cv2.resize(gray, (240, 120)), cv2.CV_64F).std() if gray.size else 0.0)
        OP.append(float(np.linalg.norm(P[1][13] - P[1][14]) / np.ptp(P[1][:, 0]) * 100))
    if len(D) < 3:
        raise SystemExit("QC: face found in too few frames to judge")
    D = np.mean(D, 0)
    return {"skin": {k: [round(float(v), 2) for v in d] for k, d in zip(REGIONS, D)},
            "background": [round(float(v), 2) for v in np.mean(BG, 0)],
            "mouth_sharpness": round(float(np.mean(SR)), 2), "source_mouth_sharpness": round(float(np.mean(SS)), 2),
            "mouth_motion": round(float(np.std(OP)), 2), "missing_face": miss, "frames": frames}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("video")
    c.add_argument("model")
    r = sub.add_parser("restore")
    r.add_argument("source")
    r.add_argument("render")
    r.add_argument("out")
    r.add_argument("model")
    r.add_argument("--crop")
    q = sub.add_parser("qc")
    q.add_argument("source")
    q.add_argument("result")
    q.add_argument("model")
    q.add_argument("--crop")
    a = ap.parse_args(argv)
    crop = [int(v) for v in a.crop.split(",")] if getattr(a, "crop", None) else None
    if a.cmd == "check":
        res = check(a.video, a.model)
    elif a.cmd == "restore":
        res = restore(a.source, a.render, a.out, a.model, crop)
    else:
        res = qc(a.source, a.result, a.model, crop)
    print(json.dumps(res))


if __name__ == "__main__":
    sys.exit(main())
