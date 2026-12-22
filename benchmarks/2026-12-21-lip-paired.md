# LatentSync 1.6 vs MuseTalk 1.5: public paired smoke test

One published, contracted-model demo pair, December 21, 2026. This is an operational screening benchmark, not overall quality, perceived realism, or a basis to change a production default. Do not execute on personal likeness or speech without consent. No model/media downloads or cloud resources are created by the project’s ordinary entrypoints; the optional comparison below is a recipe for an already available NVIDIA environment. The demonstration input belongs to the original project; do not redistribute it or the generated outputs without applicable rights.

## Frozen, matched inputs

Download `assets/demo2_video.mp4` and `assets/demo1_audio.wav` from [the official LatentSync release checkout](https://github.com/bytedance/LatentSync/tree/a229c3948406bc2cf6eaf4873e662e70c6a04746/assets) (already public fixtures, different audio/video sources); independently assemble one video and one WAV, then use identical bytes in both engines:

```bash
ffmpeg -ss 0.5 -i demo2_video.mp4 -t 2.6 \
  -vf 'fps=25,scale=512:-2,crop=512:640:0:0' -an \
  -c:v libx264 -pix_fmt yuv420p face.mp4
ffmpeg -i demo1_audio.wav -t 2.6 -ac 1 -ar 16000 -c:a pcm_s16le speech.wav
shasum -a 256 face.mp4 speech.wav
```

Frozen source video (64 frames, 2.56 s): `aa724eb7f4ef71f2701b23fedfefe28d5c7d95c7c63626512615fc1a27d54d7a`. Frozen WAV (2.600 s): `0bc7a86011aeb28544c9de5c877d22b5ceba5b73b3377af701c7a2bdd346f65e`. Encoding/library versions may give byte-different fixture generation; the non-negotiable control is to record new hashes once and reuse the same bytes for both engines. Keep the fixtures and outputs local and out of version control.

## Engines

- **LatentSync 1.6**: code commit [a229c3948406](https://github.com/bytedance/LatentSync/commit/a229c3948406bc2cf6eaf4873e662e70c6a04746); official 1.6 UNet from [model release c42c7e6](https://huggingface.co/ByteDance/LatentSync-1.6/tree/c42c7e6c8e9c213626389fa7d9a3c444b8536353); upstream `configs/unet/stage2_512.yaml`, 20 steps, guidance 1.5, seed 1247. The tested deployment used MediaPipe (neutral three-point geometry, no personal offsets) and separate GFPGAN v1.4 mouth postprocess. `backends/lip.md` documents the local upstream CLI and opt-in use of a preconfigured remote entrypoint. The measured deployment stack is not identical to plain upstream CUDA.
- **MuseTalk 1.5**: official code commit [69963839c0cd](https://github.com/TMElyralab/MuseTalk/commit/69963839c0cdb66f63a6530c98a329dc3015138b), official model revision [b32b9e5](https://huggingface.co/TMElyralab/MuseTalk/tree/b32b9e5e6dcb70f4c9206ca35d094a6e9eec5975), files `musetalkV15/{unet.pth,musetalk.json}`. Normal v15 path, FP16, no webcam/streaming mode, stock DWPose/S3FD and BiSeNet face parsing. Keep these separate from model-vendor real-time FPS claims. Test environment Linux x86-64, Python 3.11, PyTorch 2.0.1 CUDA 11.8 + torchvision 0.15.2 + torchaudio 2.0.2, NumPy 1.23.5, diffusers 0.30.2, transformers 4.39.2, OpenCV 4.9.0.80, mmcv 2.0.1 compiled wheel for PyTorch 2.0/cu118, mmdet 3.1.0, mmpose 1.1.0, mmengine 0.10.7. The legacy chumpy 0.70 wheel may require `--no-build-isolation` with pip/wheel already available. The [official install/weights instructions](https://github.com/TMElyralab/MuseTalk#installation) detail third-party SD VAE, Whisper, DWPose, BiSeNet, ResNet18 and S3FD. For production reproducibility pin and hash each of those separately as well; not all were digest-pinned in this smoke test.

From that already-prepared MuseTalk checkout, pass an input manifest of the form
`{"same_fixture":{"video_path":"/absolute/face.mp4","audio_path":"/absolute/speech.wav"}}`.
The upstream driver uses shell calls internally; use trusted simple pathnames without spaces or metacharacters and a dedicated temporary result directory:

```bash
PYTHONPATH="$PWD:$PWD/musetalk/utils" python -m scripts.inference \
  --version v15 --use_float16 --inference_config /absolute/pair.json \
  --result_dir /absolute/new-results \
  --unet_model_path models/musetalkV15/unet.pth \
  --unet_config models/musetalkV15/musetalk.json
```

Use the adapters only with assets and checkpoints you trust. Do not assume an inference process returning zero produced a usable file; check actual result, streams and full decode:
`ffmpeg -v error -xerror -i result.mp4 -map 0:v:0 -map 0:a:0 -f null -`.

## Results, NVIDIA L40S, same inputs

| Measure | LatentSync 1.6 + GFPGAN | MuseTalk 1.5 stock |
|---|---:|---:|
| Output size and FPS | 512×640, 25 | 512×640, 25 |
| Raw video frames / container duration | 67 / 2.680 s | 65 / 2.600 s |
| Cloud function wall time, including load and output | 63.6 s | 35.65 s |
| Client wait once image existed, including launch/transfer | 66 s | 41.96 s |
| Common frame sample with visible lips detected (Apple Vision) | 64/64 | 64/64 |
| Eye/nose drift relative to input, average % frame dimensions | 0.284% | 0.294% |
| Lower-face / outside-face luminance absolute difference, out of 255 | 7.61 / 1.48 | 11.35 / 0.85 |
| Replacement-audio waveform correlation to input WAV, after resampling | 0.99897 | 0.99998 |

Clock categories are deliberately separate: the LatentSync log also reported 43.2 s core model phase and 2.5 s GFPGAN; the MuseTalk driver reported a complete cold subprocess of 35.48 s, not a core-only or preloaded number. There was no repeated warm-session benchmark, and initial image build/download is omitted from run timings. Both outputs fully decoded; outside-face preservation and aperture motion are tracking proxies, not phoneme correctness, sync score, biometry, or visual preference. The audio correlation checks the **audio track content**, not correspondence between audio and visible lips. This public source came from one engine’s demo; do not describe it as an independently sampled held-out set. Treat MuseTalk as a faster candidate on this one job, not a winner in general. A real decision needs blinded viewing and independent timing scores on multiple angles, lighting, Mandarin articulation, teeth, glasses, and longer clips with pauses, both with/without common restoration.

## Rights boundary

- LatentSync code is Apache-2.0; official 1.6 weights are tagged OpenRAIL++ on the [model card](https://huggingface.co/ByteDance/LatentSync-1.6). The stock InsightFace models have separate noncommercial research terms; the tested runner used MediaPipe instead. Check exact checkpoint and restoration terms before downstream distribution or commercial use.
- The [MuseTalk developer FAQ](https://github.com/TMElyralab/MuseTalk#commercial-use-faq) says MuseTalk's official 1.5 code/weights use MIT and can run commercially. Third-party checkpoints are not automatically covered; audit S3FD and BiSeNet, plus any dataset/footage rights. The [weights NOTICE](https://huggingface.co/TMElyralab/MuseTalk/blob/main/NOTICE) separately flags HDTF issues. Do not infer clearance to redistribute those assets or commercialize the whole dependency chain.

## Second paired input: smaller-face diagnostic

Use official `demo1_video.mp4` from the same pinned checkout, taking the first 2.6 seconds without a portrait crop:
`ffmpeg -i demo1_video.mp4 -t 2.6 -vf 'fps=25,scale=640:-2:flags=bicubic' -an -c:v libx264 -pix_fmt yuv420p harder.mp4`.
The frozen 640×1138 video SHA-256 is `5a3f96db518ea71a3802165315e25cad180a6860cd26202d8208a6a34f855e63`;
use the exact same 2.600-second WAV hash as above for both. The original failure’s job manifest points to those unchanged two files; the second engine independently validated their hashes in its remote function. This deliberately preserves the earlier longer-camera-distance input; do not independently crop either model’s fixture.

- **LatentSync + test MediaPipe:** official UNet loaded, then failed with `Face not detected` during affine preparation (before generated pixels); no export. Counts as a failure of that detector/pipeline on this clip, not a comparison of the generators’ quality. Container function 21.9 seconds through the failure.
- **MuseTalk v15 stock:** the same source completed, returned H.264/AAC, 65 video frames, 25fps, 2.600 seconds, and fully decoded. Vision detected lips in 64/64 common sampled frames, and mean absolute change in normalized aperture vs original was 0.1377: a real change, not proof of phoneme match. Remote function 39.91s, after-image client wait 46.10s.
- One pass where the other preprocessor failed supports keeping MuseTalk as a robustness candidate, not activating automatic fallback or labeling it generally more accurate. Preflight and test separately against smaller/occluded faces and validate mouth motion before accepting.
