"""Run the lip-sync stage on your own Modal account (https://modal.com).

  modal run modal_app.py --jobs /abs/jobs.json

jobs.json: [{"id", "video": "/abs/25fps.mp4", "audio": "/abs/16k.wav", "out": "/abs/out.mp4"}]
Normally studio.py writes this file and calls Modal for you (LVS_LIP_MODE=modal).

What runs remotely: LatentSync 1.6 (official weights, pinned revision) with the
MediaPipe face locator patch from backends/latentsync_mediapipe.py, followed by
GFPGAN v1.4 mouth repair. One GPU container at a time, no retries, released two
seconds after the batch. The first run builds the image (about 10–15 minutes of
CPU time, cached afterwards).

Settings (environment variables on the machine that runs `modal run`):
  LVS_MODAL_GPU      GPU type, default L40S (needs >= 18 GB VRAM)
  LVS_MODAL_VOLUME   name of a Modal Volume holding your own fine-tuned UNet
  LVS_MODAL_CKPT     path of that checkpoint inside the volume, e.g. my_unet.pt
  LVS_STEPS, LVS_SEED, LVS_GUIDANCE, LVS_DEEPCACHE=0, LVS_NO_FIX=1   inference options
To use your own weights: `modal volume create lvs-weights`, then
`modal volume put lvs-weights my_unet.pt my_unet.pt`, then set
LVS_MODAL_VOLUME=lvs-weights LVS_MODAL_CKPT=my_unet.pt.
"""
import json
import os
import pathlib
import time

import modal

HERE = pathlib.Path(__file__).resolve().parent
E = os.environ.get

LATENTSYNC_COMMIT = "a229c3948406bc2cf6eaf4873e662e70c6a04746"
WEIGHTS_REVISION = "c42c7e6c8e9c213626389fa7d9a3c444b8536353"  # ByteDance/LatentSync-1.6
GFPGAN_URL = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth"
GFPGAN_SHA256 = "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad"
LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")
LANDMARKER_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"

app = modal.App("lvs-lipsync")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("ffmpeg", "git", "curl", "libgl1", "libglib2.0-0", "libegl1", "libgles2")
    .pip_install("torch==2.5.1", "torchvision==0.20.1")
    .pip_install(
        "diffusers==0.32.2", "transformers==4.48.0", "decord==0.6.0", "accelerate==0.26.1", "einops==0.7.0",
        "omegaconf==2.3.0", "opencv-python==4.9.0.80", "mediapipe==0.10.15", "python_speech_features==0.6",
        "librosa==0.10.1", "scenedetect==0.6.1", "ffmpeg-python==0.2.0", "imageio==2.31.1",
        "imageio-ffmpeg==0.5.1", "lpips==0.1.4", "face-alignment==1.4.1", "huggingface-hub==0.30.2",
        "numpy==1.26.4", "kornia==0.8.0", "DeepCache==0.1.1", "setuptools<81")
    .pip_install("gfpgan==1.3.8", "basicsr==1.4.2", "facexlib==0.3.0", "numpy==1.26.4",
                 "opencv-python==4.9.0.80", extra_options="--no-build-isolation")
    .add_local_file(str(HERE / "backends/latentsync_mediapipe.py"), "/opt/lvs/latentsync_mediapipe.py", copy=True)
    .run_commands(
        # basicsr 1.4.2 imports a torchvision module that was renamed
        "sed -i 's/torchvision.transforms.functional_tensor/torchvision.transforms.functional/' "
        "$(python -c 'import site;print(site.getsitepackages()[0])')/basicsr/data/degradations.py",
        f"git clone https://github.com/bytedance/LatentSync.git /ls && git -C /ls checkout {LATENTSYNC_COMMIT}",
        "python /opt/lvs/latentsync_mediapipe.py /ls",
        f"huggingface-cli download ByteDance/LatentSync-1.6 whisper/tiny.pt latentsync_unet.pt "
        f"--revision {WEIGHTS_REVISION} --local-dir /ls/checkpoints",
        "huggingface-cli download stabilityai/sd-vae-ft-mse",
        f"mkdir -p /models && curl -fsSL {GFPGAN_URL} -o /models/GFPGANv1.4.pth",
        f"echo '{GFPGAN_SHA256}  /models/GFPGANv1.4.pth' | sha256sum -c",
        f"curl -fsSL '{LANDMARKER_URL}' -o /models/face_landmarker.task",
        f"echo '{LANDMARKER_SHA256}  /models/face_landmarker.task' | sha256sum -c")
    .env({"HF_HUB_OFFLINE": "1", "LVS_LATENTSYNC": "/ls", "LVS_GFPGAN": "/models/GFPGANv1.4.pth",
          "LVS_LANDMARKER": "/models/face_landmarker.task", "LATENTSYNC_MP_MODEL": "/models/face_landmarker.task",
          # the container re-reads this file: it must see the same volume list as the caller
          "LVS_MODAL_VOLUME": E("LVS_MODAL_VOLUME", "")})
    .add_local_dir(str(HERE / "cloud"), "/opt/lvs/cloud")
)
volumes = {"/weights": modal.Volume.from_name(E("LVS_MODAL_VOLUME"))} if E("LVS_MODAL_VOLUME") else {}


@app.function(image=image, gpu=E("LVS_MODAL_GPU", "L40S"), volumes=volumes, timeout=1500, max_containers=1,
              retries=0, scaledown_window=2, memory=24576, cpu=4)
def lipsync(jobs, options):
    import subprocess
    t0 = time.time()
    work = pathlib.Path("/tmp/jobs")
    work.mkdir(exist_ok=True)
    local = []
    for j in jobs:
        (work / f"{j['id']}.mp4").write_bytes(j["video"])
        (work / f"{j['id']}.wav").write_bytes(j["audio"])
        local.append({"id": j["id"], "video": f"{work}/{j['id']}.mp4", "audio": f"{work}/{j['id']}.wav",
                      "out": f"{work}/{j['id']}.out.mp4"})
    (work / "jobs.json").write_text(json.dumps(local))
    ckpt = f"/weights/{options['ckpt']}" if options.get("ckpt") else "checkpoints/latentsync_unet.pt"
    cmd = ["python", "/opt/lvs/cloud/latentsync_batch.py", str(work / "jobs.json"), "--ckpt", ckpt,
           "--config", "configs/unet/stage2_512.yaml", "--steps", str(options["steps"]), "--seed", str(options["seed"]),
           "--guidance", str(options.get("guidance", 1.5))]
    if options["deepcache"]:
        cmd.append("--deepcache")
    if options["no_fix"]:
        cmd.append("--no-fix")
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/ls")
    done = [j for j in local if f"JOB_OK {j['id']} " in p.stdout and os.path.exists(j["out"])]
    return {"log": p.stdout[-12000:], "seconds": round(time.time() - t0, 1),
            "out": {j["id"]: pathlib.Path(j["out"]).read_bytes() for j in done}}


@app.local_entrypoint()
def main(jobs: str):
    spec = json.loads(pathlib.Path(jobs).read_text(encoding="utf-8"))
    options = {"ckpt": E("LVS_MODAL_CKPT"), "steps": int(E("LVS_STEPS", "20")), "seed": int(E("LVS_SEED", "1247")), "guidance": float(E("LVS_GUIDANCE", "1.5")),
               "deepcache": E("LVS_DEEPCACHE", "1") == "1", "no_fix": E("LVS_NO_FIX") == "1"}
    if options["ckpt"] and not E("LVS_MODAL_VOLUME"):
        raise SystemExit("LVS_MODAL_CKPT needs LVS_MODAL_VOLUME (the volume that holds it)")
    t0 = time.time()
    payload = [{"id": j["id"], "video": pathlib.Path(j["video"]).read_bytes(),
                "audio": pathlib.Path(j["audio"]).read_bytes()} for j in spec]
    r = lipsync.remote(payload, options)
    for j in spec:
        if j["id"] in r["out"]:
            pathlib.Path(j["out"]).write_bytes(r["out"][j["id"]])
    print(r["log"])
    print(f"MODAL_DONE {len(r['out'])}/{len(spec)} gpu {r['seconds']}s, wall {time.time() - t0:.0f}s")
    if len(r["out"]) != len(spec):
        raise SystemExit(1)
