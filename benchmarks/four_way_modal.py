"""Stock Wav2Lip (GAN) and MuseTalk 1.5 on Modal, for the four-way comparison in
2026-12-21-four-way.md. LatentSync runs through the project's own modal_app.py.

    modal run benchmarks/four_way_modal.py --engine wav2lip --face face.mp4 --audio speech16k.wav --out out.mp4

Each engine runs as published (upstream defaults); only what new library versions
require is changed, listed in IMAGE notes below. App name: lvs-bench. One L40S,
no retries, nothing stored between runs.
"""
import time
from pathlib import Path

import modal

W2L_COMMIT = "bac9a81"  # Rudrabha/Wav2Lip master, README-only commits since 2023
W2L_WEIGHTS = ("camenduru/Wav2Lip", "bfcd9263d1ccb60ab724f074e7c1b3555f6cb162")
W2L_GAN_SHA = "ca9ab7b7b812c0e80a6e70a5977c545a1e8a365a6c49d5e533023c034d7ac3d8"
S3FD_SHA = "619a31681264d3f7f7fc7a16a42cbbe8b23f31a256f75a366e5a1bcd59b33543"
MT_COMMIT = "69963839c0cdb66f63a6530c98a329dc3015138b"
MT_WEIGHTS = ("TMElyralab/MuseTalk", "b32b9e5e6dcb70f4c9206ca35d094a6e9eec5975")
BISENET = ("camenduru/MuseTalk", "5cfe77e50e1dc10ac599e5340d610d69a5086af2")
BISENET_SHA = "468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567"

app = modal.App("lvs-bench")


def _check(path, digest):
    return f"echo '{digest}  {path}' | sha256sum -c -"


# Wav2Lip: torch 2.0 instead of 1.1; librosa 0.9 needs keyword arguments for filters.mel.
w2l_image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.0.1", "torchvision==0.15.2", index_url="https://download.pytorch.org/whl/cu118")
    .pip_install("numpy==1.23.5", "librosa==0.9.2", "opencv-python-headless==4.9.0.80", "tqdm",
                 "numba==0.58.1", "huggingface_hub==0.30.2")
    .run_commands(
        f"git clone https://github.com/Rudrabha/Wav2Lip.git /w2l && git -C /w2l checkout {W2L_COMMIT}",
        "sed -i 's/librosa.filters.mel(hp.sample_rate, hp.n_fft,/librosa.filters.mel(sr=hp.sample_rate, n_fft=hp.n_fft,/' /w2l/audio.py",
        f"python -c \"from huggingface_hub import hf_hub_download as d; import shutil;"
        f"shutil.copy(d('{W2L_WEIGHTS[0]}','checkpoints/wav2lip_gan.pth',revision='{W2L_WEIGHTS[1]}'),'/w2l/wav2lip_gan.pth');"
        f"shutil.copy(d('{W2L_WEIGHTS[0]}','checkpoints/s3fd-619a316812.pth',revision='{W2L_WEIGHTS[1]}'),"
        f"'/w2l/face_detection/detection/sfd/s3fd.pth')\"",
        _check("/w2l/wav2lip_gan.pth", W2L_GAN_SHA),
        _check("/w2l/face_detection/detection/sfd/s3fd.pth", S3FD_SHA),
    )
)

# MuseTalk 1.5: the README's environment (torch 2.0.1 cu118, mmcv 2.0.1, mmdet 3.1.0, mmpose 1.1.0);
# training-only packages (tensorflow, tensorboard, gradio) left out.
mt_image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("ffmpeg", "git", "curl", "libgl1", "libglib2.0-0", "build-essential")
    .pip_install("torch==2.0.1", "torchvision==0.15.2", "torchaudio==2.0.2",
                 index_url="https://download.pytorch.org/whl/cu118")
    .pip_install("diffusers==0.30.2", "accelerate==0.28.0", "numpy==1.23.5", "opencv-python==4.9.0.80",
                 "soundfile==0.12.1", "transformers==4.39.2", "huggingface_hub==0.30.2", "librosa==0.11.0",
                 "einops==0.8.1", "omegaconf", "ffmpeg-python", "moviepy==1.0.3", "imageio[ffmpeg]", "requests",
                 "openmim", "mmengine==0.10.7", "setuptools<70", "wheel")
    .run_commands(
        "pip install mmcv==2.0.1 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html",
        "pip install --no-build-isolation chumpy==0.70",
        "pip install mmdet==3.1.0 mmpose==1.1.0",
        f"git clone https://github.com/TMElyralab/MuseTalk.git /mt && git -C /mt checkout {MT_COMMIT}",
        "cd /mt && python -c \"from huggingface_hub import hf_hub_download as d, snapshot_download as s;"
        f"s('{MT_WEIGHTS[0]}',revision='{MT_WEIGHTS[1]}',local_dir='models',allow_patterns=['musetalkV15/*']);"
        "s('stabilityai/sd-vae-ft-mse',local_dir='models/sd-vae',allow_patterns=['config.json','diffusion_pytorch_model.bin']);"
        "s('openai/whisper-tiny',local_dir='models/whisper',allow_patterns=['config.json','pytorch_model.bin','preprocessor_config.json']);"
        "s('yzd-v/DWPose',local_dir='models/dwpose',allow_patterns=['dw-ll_ucoco_384.pth']);"
        f"s('{BISENET[0]}',revision='{BISENET[1]}',local_dir='models/bisenet',allow_patterns=['face-parse-bisent/79999_iter.pth'])\"",
        "mkdir -p /mt/models/face-parse-bisent && mv /mt/models/bisenet/face-parse-bisent/79999_iter.pth /mt/models/face-parse-bisent/",
        _check("/mt/models/face-parse-bisent/79999_iter.pth", BISENET_SHA),
        "curl -fsSL https://download.pytorch.org/models/resnet18-5c106cde.pth -o /mt/models/face-parse-bisent/resnet18-5c106cde.pth",
        "cd /mt/models && sha256sum musetalkV15/unet.pth sd-vae/diffusion_pytorch_model.bin whisper/pytorch_model.bin "
        "dwpose/dw-ll_ucoco_384.pth face-parse-bisent/*.pth > /mt/weights.sha256",
    )
)

GPU = dict(gpu="L40S", timeout=1800, retries=0, max_containers=1, scaledown_window=2)


def _run(cmd, cwd, env=None):
    import subprocess
    t = time.time()
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    log = (p.stdout + p.stderr)[-6000:]
    if p.returncode:
        raise RuntimeError(f"exit {p.returncode}\n{log}")
    return time.time() - t, log


@app.function(image=w2l_image, **GPU)
def wav2lip(face: bytes, audio: bytes) -> dict:
    import os
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "face.mp4").write_bytes(face)
    (d / "speech.wav").write_bytes(audio)
    os.makedirs("/w2l/temp", exist_ok=True)
    secs, log = _run(["python", "inference.py", "--checkpoint_path", "wav2lip_gan.pth", "--face", str(d / "face.mp4"),
                      "--audio", str(d / "speech.wav"), "--outfile", str(d / "out.mp4")], "/w2l")
    return {"video": (d / "out.mp4").read_bytes(), "secs": secs, "log": log}


@app.function(image=mt_image, **GPU)
def musetalk(face: bytes, audio: bytes) -> dict:
    import os
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "face.mp4").write_bytes(face)
    (d / "speech.wav").write_bytes(audio)
    (d / "task.yaml").write_text(f'task_0:\n video_path: "{d}/face.mp4"\n audio_path: "{d}/speech.wav"\n')
    env = dict(os.environ, PYTHONPATH="/mt:/mt/musetalk/utils")
    secs, log = _run(["python", "-m", "scripts.inference", "--version", "v15", "--inference_config", str(d / "task.yaml"),
                      "--result_dir", str(d / "res"), "--unet_model_path", "models/musetalkV15/unet.pth",
                      "--unet_config", "models/musetalkV15/musetalk.json", "--output_vid_name", "out.mp4"],
                     "/mt", env)
    return {"video": (d / "res" / "v15" / "out.mp4").read_bytes(), "secs": secs, "log": log,
            "weights": Path("/mt/weights.sha256").read_text()}


@app.local_entrypoint()
def main(engine: str, face: str, audio: str, out: str):
    dest = Path(out)
    if dest.exists():
        raise SystemExit(f"refusing to overwrite {dest}")
    fn = {"wav2lip": wav2lip, "musetalk": musetalk}[engine]
    t = time.time()
    r = fn.remote(Path(face).read_bytes(), Path(audio).read_bytes())
    dest.write_bytes(r["video"])
    print(r["log"][-1500:])
    if "weights" in r:
        print(r["weights"])
    print(f"BENCH_DONE {engine} inference {r['secs']:.1f}s client {time.time() - t:.1f}s")
