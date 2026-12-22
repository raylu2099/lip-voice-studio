#!/usr/bin/env python3
"""Mouth repair after lip sync: restore each face with GFPGAN v1.4 and blend back
only a feathered region around the lips (teeth and lip edges get sharper; the
rest of the face is untouched).

Face alignment uses five MediaPipe landmarks (pupils, nose tip, mouth corners)
mapped to the same FFHQ 512 template facexlib uses, so no RetinaFace pass is
needed. GFPGAN runs in batches, full precision: half precision produced NaNs
that show up as black blotches on the mouth.

  python mouth_fix.py IN.mp4 OUT.mp4 --gfpgan GFPGANv1.4.pth --landmarker face_landmarker.task
"""
import argparse
import os
import subprocess
import time

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks.python import BaseOptions, vision

LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
# facexlib FFHQ 512 five-point template: left eye, right eye (image sides), nose tip, mouth corners
TEMPLATE = np.array([[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
                     [201.26117, 371.41043], [313.08905, 371.15118]], np.float32)
FIVE = [468, 473, 1, 61, 291]  # MediaPipe indices for the same five points


class MouthFixer:
    def __init__(self, gfpgan_path, landmarker_path, device="cuda", batch=16):
        from gfpgan.archs.gfpganv1_clean_arch import GFPGANv1Clean
        self.dev = torch.device(device)
        net = GFPGANv1Clean(out_size=512, num_style_feat=512, channel_multiplier=2, decoder_load_path=None,
                            fix_decoder=False, num_mlp=8, input_is_latent=True, different_w=True,
                            narrow=1, sft_half=True)
        state = torch.load(gfpgan_path, map_location="cpu")
        net.load_state_dict(state["params_ema"] if "params_ema" in state else state["params"], strict=True)
        self.net = net.eval().to(self.dev)
        self.batch = batch
        self.landmarker_path = landmarker_path

    @torch.no_grad()
    def _restore(self, crops):
        x = torch.from_numpy(np.stack(crops)[..., ::-1].copy()).to(self.dev).permute(0, 3, 1, 2).float()
        x = ((x / 255.0 - 0.5) / 0.5).contiguous()
        y = self.net(x, return_rgb=False, randomize_noise=True)[0]
        if not torch.isfinite(y).all():
            raise RuntimeError("mouth repair produced invalid values (NaN)")
        y = ((y.float().clamp(-1, 1) + 1) / 2 * 255.0).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return [im[..., ::-1] for im in y]

    def run(self, inp, out, alpha=1.0, log=print):
        t0 = time.time()
        cap = cv2.VideoCapture(inp)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        W, H = int(cap.get(3)), int(cap.get(4))
        tmp = out + ".noaudio.mp4"
        enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "14",
                                "-preset", "medium", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
        lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.landmarker_path),
            running_mode=vision.RunningMode.VIDEO, num_faces=1))
        scale = min(1.0, 960.0 / max(W, H))  # landmarks are normalised; a smaller image is enough
        pending, prev, n = [], None, 0

        def flush():
            todo = [p for p in pending if p[1] is not None]
            if todo:
                for p, r in zip(todo, self._restore([p[2] for p in todo])):
                    p.append(r)
            for p in pending:
                frame = p[0]
                if p[1] is not None:
                    M, poly, k, face = p[1], p[3], p[4], p[5]
                    x0, y0 = np.maximum(poly.min(0) - k, 0).astype(int)
                    x1, y1 = np.minimum(poly.max(0) + k, [W - 1, H - 1]).astype(int)
                    w, h = x1 - x0 + 1, y1 - y0 + 1
                    inv = cv2.invertAffineTransform(M)
                    inv[:, 2] -= (x0, y0)
                    back = cv2.warpAffine(face, inv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    mask = np.zeros((h, w), np.float32)
                    cv2.fillPoly(mask, [(poly - (x0, y0)).astype(np.int32)], 1.0)
                    mask = cv2.GaussianBlur(mask, (k | 1, k | 1), 0)[..., None] * alpha
                    roi = frame[y0:y1 + 1, x0:x1 + 1].astype(np.float32)
                    frame[y0:y1 + 1, x0:x1 + 1] = (back * mask + roi * (1 - mask)).clip(0, 255).astype(np.uint8)
                enc.stdin.write(frame.tobytes())
            pending.clear()

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
            r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                             data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB)), int(n * 1000 / fps))
            if r.face_landmarks:
                P = np.array([[q.x * W, q.y * H] for q in r.face_landmarks[0]], np.float32)
                M, _ = cv2.estimateAffinePartial2D(P[FIVE], TEMPLATE, method=cv2.LMEDS)
                lips = P[LIPS]
                c = lips.mean(0)
                width = lips[:, 0].max() - lips[:, 0].min()
                poly = (lips - c) * np.array([1.25, 1.45]) + c  # widen 25 %, heighten 45 %
                prev = (M, poly, int(width * 0.35) | 1)
            if prev is None:
                pending.append([frame, None])
            else:
                M, poly, k = prev
                crop = cv2.warpAffine(frame, M, (512, 512), borderMode=cv2.BORDER_CONSTANT, borderValue=(135, 133, 132))
                pending.append([frame, M, crop, poly, k])
            n += 1
            if len(pending) >= self.batch:
                flush()
        flush()
        lm.close()
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("encoding the repaired video failed")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-i", inp, "-map", "0:v", "-map", "1:a?",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", out], check=True)
        os.remove(tmp)
        log(f"mouth_fix {n} frames {time.time() - t0:.1f}s -> {out}")
        return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--gfpgan", default=os.environ.get("LVS_GFPGAN"))
    ap.add_argument("--landmarker", default=os.environ.get("LVS_LANDMARKER"))
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    MouthFixer(a.gfpgan, a.landmarker, a.device).run(a.inp, a.out, a.alpha)
