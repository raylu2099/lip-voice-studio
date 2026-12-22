# Lip sync: LatentSync 1.6 + GFPGAN

`backends/latentsync.py` reads the jobs file written by `studio.py` and runs lip sync either on a local NVIDIA GPU (`LVS_LIP_MODE=cuda`, default) or on your own Modal account (`LVS_LIP_MODE=modal`). Both run the same worker, `cloud/latentsync_batch.py`: LatentSync 1.6 with a MediaPipe face locator, then GFPGAN v1.4 mouth repair. Licences: [THIRD_PARTY.md](../THIRD_PARTY.md) — the code is Apache-2.0, the 1.6 weights are CreativeML Open RAIL++-M with use restrictions.

```json
[{"id": "shot", "video": "/abs/25fps.mp4", "audio": "/abs/16k-mono.wav", "out": "/abs/out.mp4"}]
```

Outputs are written only when every job succeeded; an existing output is never overwritten.

## Modal (no GPU of your own)

```sh
pip install 'modal<1.7' && modal setup
export LVS_LIP_MODE=modal
export LVS_ALLOW_UPLOAD=1        # the shot and the speech are uploaded to your Modal account, which is billed
```

`modal_app.py` defines the app `lvs-lipsync`. The first run builds its image (LatentSync at a pinned commit, the 1.6 weights at a pinned revision, GFPGAN and the face landmarker checked by SHA-256), which takes 10–15 minutes once. Each call starts one GPU container (default L40S, change with `LVS_MODAL_GPU`), never retries, and releases the GPU two seconds after the batch. Nothing is stored on Modal between runs. `LVS_MODAL_EXECUTABLE` points to a different `modal` program if needed; `LVS_LIP_TIMEOUT` (seconds, default 2400) bounds the client wait.

Your own fine-tuned UNet:

```sh
modal volume create lvs-weights
modal volume put lvs-weights my_unet.pt my_unet.pt
export LVS_MODAL_VOLUME=lvs-weights LVS_MODAL_CKPT=my_unet.pt
```

If you share fine-tuned weights, the Open RAIL++-M redistribution conditions apply.

## Local NVIDIA GPU (Linux)

18 GB of VRAM or more.

```sh
git clone https://github.com/bytedance/LatentSync.git && cd LatentSync
git checkout a229c3948406bc2cf6eaf4873e662e70c6a04746
python3.10 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install mediapipe==0.10.15 gfpgan==1.3.8 basicsr==1.4.2 facexlib==0.3.0 --no-build-isolation
# basicsr 1.4.2 imports a module newer torchvision renamed:
sed -i 's/torchvision.transforms.functional_tensor/torchvision.transforms.functional/' \
  "$(python -c 'import site;print(site.getsitepackages()[0])')/basicsr/data/degradations.py"
huggingface-cli download ByteDance/LatentSync-1.6 whisper/tiny.pt latentsync_unet.pt \
  --revision c42c7e6c8e9c213626389fa7d9a3c444b8536353 --local-dir checkpoints
curl -fL https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth -o GFPGANv1.4.pth
curl -fL https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
  -o face_landmarker.task
export LATENTSYNC_MP_MODEL=$PWD/face_landmarker.task
python /path/to/lip-voice-studio/backends/latentsync_mediapipe.py "$PWD"   # replace InsightFace with MediaPipe

export LVS_LIP_MODE=cuda LATENTSYNC_ROOT=$PWD LATENTSYNC_PYTHON=$PWD/.venv/bin/python
export LVS_GFPGAN=$PWD/GFPGANv1.4.pth LVS_LANDMARKER=$PWD/face_landmarker.task
```

`latentsync_mediapipe.py` patches only `latentsync/utils/face_detector.py` and `image_processor.py` of that checkout, refuses any other upstream commit and refuses to patch twice. Without it the upstream code uses InsightFace models, which are licensed for non-commercial research only.

## Settings (both modes)

| Variable | Default | Meaning |
|---|---|---|
| `LVS_STEPS` | 20 | diffusion steps |
| `LVS_GUIDANCE` | 1.5 | how hard the mouth follows the audio, 1.0–4.0. On one 20 s test clip 2.0 opened the mouth more on speech and tracked loudness better; 2.5 looked exaggerated (pursed lips) and darkened the chin more |
| `LVS_SEED` | 1247 | random seed |
| `LVS_DEEPCACHE` | 1 | `0` turns DeepCache off (slower, sometimes cleaner) |
| `LVS_NO_FIX` | unset | `1` skips GFPGAN mouth repair |
| `LATENTSYNC_CKPT` | `checkpoints/latentsync_unet.pt` | your own UNet (CUDA mode) |
| `LATENTSYNC_CONFIG` | `configs/unet/stage2_512.yaml` | inference config (CUDA mode) |

The shot sent to the model is the source at 25 fps and its original resolution; when the face is small, `studio.py` sends an enlarged crop and pastes the result back. Only the lower face of the render is used in the final video.

## MuseTalk 1.5 (experimental)

`backends/musetalk.py` takes the same jobs file and runs a prepared local MuseTalk 1.5 checkout (`MUSETALK_ROOT`, `MUSETALK_TIMEOUT`). It is kept for comparisons ([BENCHMARK.md](../BENCHMARK.md)); it has no Modal mode and no mouth repair.
