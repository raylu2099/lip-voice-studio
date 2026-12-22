#!/usr/bin/env python3
"""Lip sync a batch on one GPU: load LatentSync 1.6 and GFPGAN once, then for each
job run "lip sync -> mouth repair". Runs inside a LatentSync checkout's Python
environment (CUDA). Used by the Modal app and by the local CUDA backend.

  python latentsync_batch.py jobs.json [--ckpt UNET.pt] [--config configs/unet/stage2_512.yaml]
                             [--steps 20] [--guidance 1.5] [--seed 1247] [--deepcache] [--no-fix]

jobs.json: [{"id", "video": "/abs/25fps.mp4", "audio": "/abs/16k-mono.wav", "out": "/abs/out.mp4"}]
Prints "JOB_OK <id>" or "JOB_FAIL <id> <reason>" per job and "BATCH_DONE ok/total" at the end.
Environment: LVS_LATENTSYNC (checkout, default cwd), LVS_GFPGAN (GFPGANv1.4.pth),
LVS_LANDMARKER (face_landmarker.task).
"""
import argparse
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
CHECKOUT = os.environ.get("LVS_LATENTSYNC", os.getcwd())
sys.path.insert(0, HERE)
sys.path.insert(0, CHECKOUT)
os.chdir(CHECKOUT)

import torch  # noqa: E402
from accelerate.utils import set_seed  # noqa: E402
from diffusers import AutoencoderKL, DDIMScheduler  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from latentsync.models.unet import UNet3DConditionModel  # noqa: E402
from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline  # noqa: E402
from latentsync.whisper.audio2feature import Audio2Feature  # noqa: E402


def load_pipeline(config_path, ckpt, deepcache):
    config = OmegaConf.load(config_path)
    dtype = torch.float16 if torch.cuda.get_device_capability()[0] > 7 else torch.float32
    scheduler = DDIMScheduler.from_pretrained("configs")
    whisper = "checkpoints/whisper/small.pt" if config.model.cross_attention_dim == 768 else "checkpoints/whisper/tiny.pt"
    audio_encoder = Audio2Feature(model_path=whisper, device="cuda", num_frames=config.data.num_frames,
                                  audio_feat_length=config.data.audio_feat_length)
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype)
    vae.config.scaling_factor = 0.18215
    vae.config.shift_factor = 0
    unet, _ = UNet3DConditionModel.from_pretrained(OmegaConf.to_container(config.model), ckpt, device="cpu")
    pipe = LipsyncPipeline(vae=vae, audio_encoder=audio_encoder, unet=unet.to(dtype=dtype),
                           scheduler=scheduler).to("cuda")
    if deepcache:
        from DeepCache import DeepCacheSDHelper
        helper = DeepCacheSDHelper(pipe=pipe)
        helper.set_params(cache_interval=3, cache_branch_id=0)
        helper.enable()
    return pipe, config, dtype


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--ckpt", default="checkpoints/latentsync_unet.pt")
    ap.add_argument("--config", default="configs/unet/stage2_512.yaml")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=1247)
    ap.add_argument("--deepcache", action="store_true")
    ap.add_argument("--no-fix", action="store_true", help="skip the GFPGAN mouth repair")
    a = ap.parse_args()
    with open(a.jobs, encoding="utf-8") as f:
        jobs = json.load(f)
    t0 = time.time()
    pipe, config, dtype = load_pipeline(a.config, a.ckpt, a.deepcache)
    fixer = None
    if not a.no_fix:
        from mouth_fix import MouthFixer
        fixer = MouthFixer(os.environ["LVS_GFPGAN"], os.environ["LVS_LANDMARKER"], "cuda")
    print(f"LOADED {time.time() - t0:.1f}s", flush=True)
    ok = 0
    for j in jobs:
        t1 = time.time()
        try:
            d = os.path.dirname(j["out"])
            os.makedirs(d, exist_ok=True)
            raw = j["out"] if fixer is None else os.path.join(d, j["id"] + "_raw.mp4")
            set_seed(a.seed)
            pipe(video_path=j["video"], audio_path=j["audio"], video_out_path=raw,
                 num_frames=config.data.num_frames, num_inference_steps=a.steps, guidance_scale=a.guidance,
                 weight_dtype=dtype, width=config.data.resolution, height=config.data.resolution,
                 mask_image_path=config.data.mask_image_path, temp_dir=os.path.join(d, "tmp_" + j["id"]))
            t2 = time.time()
            if fixer:
                fixer.run(raw, j["out"])
            ok += 1
            print(f"JOB_OK {j['id']} lipsync {t2 - t1:.1f}s mouth-fix {time.time() - t2:.1f}s", flush=True)
        except Exception as exc:  # report and continue with the next job
            traceback.print_exc()
            print(f"JOB_FAIL {j['id']} {exc}", flush=True)
    print(f"BATCH_DONE {ok}/{len(jobs)} total {time.time() - t0:.1f}s", flush=True)
    return 0 if ok == len(jobs) else 1


if __name__ == "__main__":
    sys.exit(main())
