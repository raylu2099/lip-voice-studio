# lip-voice-studio

Make a talking-head shot say a new script: your cloned voice reads the text, and only the mouth is changed to match.

[简体中文](README.zh-CN.md)

> **Four-way comparison** on the maintainer's own footage (AI-generated, shown with the speaker's consent). Left to right: source, Wav2Lip, LatentSync 1.6, MuseTalk 1.5, this tool. [Video with sound](https://github.com/raylu2099/lip-voice-studio/releases/download/v0.1.0/four-way-comparison.mp4) · [method and scores](benchmarks/2026-12-21-four-way.md)
>
> **20-second follow-up**, stock LatentSync 1.6 vs this tool only (same disclaimer): [video with sound](https://github.com/raylu2099/lip-voice-studio/releases/download/v0.1.0/two-way-20s-comparison.mp4) · [method and scores](benchmarks/2026-12-22-two-way-20s.md)
>
> ![Lower face at frame 55: source, Wav2Lip, LatentSync, MuseTalk, lip-voice-studio](https://github.com/raylu2099/lip-voice-studio/releases/download/v0.1.0/four-way-lower-face-frame-55.png)

```sh
python3 studio.py run --face face.mp4 --ref ref.wav --ref-text ref.txt \
  --script new.txt --output result.mp4
```

If a run stops halfway (network, GPU quota, a line the voice model keeps misreading), run the **same command** again: finished steps are reused, including the paid GPU render.

## What it does

| Step | How |
|---|---|
| Voice | The script is split into segments (whole sentences, never across paragraphs). Each segment is read several times by **Qwen3-TTS** (voice cloned from `ref.wav`; dots.tts is an alternative). Every take is transcribed locally with **Whisper large-v3-turbo** and compared with the script — Chinese by pinyin, numbers as whole numbers — and a take with a wrong, missing or extra word is rejected. Only failed segments are read again. Pauses at commas and full stops are lengthened to a natural length. |
| Face check | **MediaPipe Face Landmarker** must find the face in every frame, otherwise the run stops before any GPU time is spent. A small face (under 30 % of the frame width) is cropped and enlarged for the lip-sync model, then scaled back and pasted in. |
| Lip sync | **LatentSync 1.6** (ByteDance) with a MediaPipe face locator, followed by **GFPGAN v1.4** repair of the mouth area, on a local NVIDIA GPU or on your own Modal account. |
| Colour | Only the mouth and lower face of the render are kept; everything else is the untouched source. The lower face is shifted to the source's skin tone, working on YUV planes throughout (each RGB round trip darkens the picture). |
| QC | The result is compared with the source: cheek, forehead and chin colour, background, mouth sharpness, mouth movement, frame count. A visibly worse shot is not exported (exit code 4); look at it and rerun with `--accept-qc` if it is fine. |
| Output | Same resolution as the source, 25 fps H.264, 48 kHz AAC, decoded end to end before it is published. An existing output is never overwritten. |

## Install

Requirements everywhere: Python 3.10+, FFmpeg and ffprobe (with libx264).

### macOS on Apple Silicon (voice locally, lip sync on Modal)

```sh
git clone <this repository> && cd lip-voice-studio
uv venv --python 3.12 .venv-voice
uv pip install --python .venv-voice/bin/python \
  'mlx-audio==0.6.10' 'mlx==0.32.5' 'numpy<3' soundfile 'huggingface-hub>=0.30' transformers pypinyin
uv venv --python 3.12 .venv-face
uv pip install --python .venv-face/bin/python 'mediapipe==0.10.21' 'numpy<2' opencv-python-headless
pip install 'modal<1.7' && modal setup        # your own Modal account
export LVS_VOICE_PYTHON=$PWD/.venv-voice/bin/python
export LVS_FACE_PYTHON=$PWD/.venv-face/bin/python
export LVS_LIP_MODE=modal LVS_ALLOW_UPLOAD=1  # opt in: the shot and the speech are uploaded to Modal
python3 studio.py doctor --models all
```

The first run downloads Qwen3-TTS (about 4 GB), Whisper large-v3-turbo (about 1.6 GB) and the face landmarker (3.6 MB), and builds the Modal image (about 10–15 minutes, once). Details: [voice](backends/voice.md), [lip sync](backends/lip.md).

### Linux with an NVIDIA GPU (everything local)

18 GB of VRAM or more. Install LatentSync as described in [backends/lip.md](backends/lip.md), then:

```sh
python3 -m venv .venv && .venv/bin/pip install faster-whisper pypinyin mediapipe==0.10.21 opencv-python-headless
export LVS_ASR_PYTHON=$PWD/.venv/bin/python LVS_FACE_PYTHON=$PWD/.venv/bin/python
export LVS_LIP_MODE=cuda LATENTSYNC_ROOT=/path/to/LatentSync LATENTSYNC_PYTHON=/path/to/latentsync/python
export LVS_GFPGAN=/path/to/GFPGANv1.4.pth LVS_LANDMARKER=/path/to/face_landmarker.task
```

Qwen3-TTS through mlx-audio runs on Apple Silicon only. On Linux, make the speech with any voice tool you are licensed to use and run `studio.py sync --face face.mp4 --audio speech.wav --output result.mp4`, or write a voice backend for another model (the task format is in [backends/voice.md](backends/voice.md)).

## Example

```sh
cat > new.txt <<'TXT'
Hello, this is a short test. The new version is 35% faster.

We only change the mouth; the rest of the picture stays as it was.
TXT
python3 studio.py run --face face.mp4 --ref ref.wav --ref-text ref.txt --script new.txt --output result.mp4
```

- `face.mp4`: one continuous shot, face visible and roughly frontal in every frame, at least as long as the new speech (or add `--loop-video`). `--start 12.5` picks a later start point.
- `ref.wav`: 5–20 seconds of clean speech by the same person; `ref.txt` is exactly what is said in it (not the new script).
- A word the voice model keeps getting wrong: `--say 'WRITTEN=SPOKEN'` (for example a homophone).
- Voice only: `studio.py clone ... --output speech.wav`. Lip sync only: `studio.py sync --face ... --audio speech.wav ...`.
- Keep intermediate files with `--keep-work`; they are in `result.mp4.work/` (per-take transcripts in `voice/seg*/state.json`, QC numbers in `qc.json`).

## Cost

Voice and transcription run on your Mac: no cost. Lip sync on Modal is billed per second of GPU time to your account. On an L40S (listed at about $1.95 per hour when this was written) a 10-second shot takes roughly 3–5 minutes including container start and GFPGAN, so about **$0.10–0.20 per shot**; the first run also spends 10–15 minutes of CPU building the image (a few cents). Check current prices on modal.com and run `modal billing` (or the dashboard) after your first shot. Our own measured run is in [TESTING.md](TESTING.md).

## Common errors

| Message | What to do |
|---|---|
| `face check failed: no face found in N of M frames` | Use a shot where the face is visible and not turned away in every frame, or trim with `--start`. |
| `segment N failed after 3 rounds … heard: …` | The voice model keeps misreading that sentence. Reword it, use `--say`, or add `--rounds`. Finished segments are kept. |
| `QC failed: chin colour differs …` (exit 4) | Compare `result.mp4.work/restored.mp4` with `source25.mp4`. Rerun with `--accept-qc` if it looks right. |
| `Modal uploads the video … set LVS_ALLOW_UPLOAD=1` | Lip sync on Modal is opt-in because it uploads the media and bills your account. |
| `source video is shorter than the speech` | Use a longer shot, shorten the script, or add `--loop-video`. |
| `output already exists` | Choose a new output name; nothing is overwritten. |

## Status and known issues

Tested for real (see [TESTING.md](TESTING.md) and [benchmarks/](benchmarks/)): voice cloning and checking on an Apple Silicon Mac; lip sync on Modal (L40S); colour match, QC and export on a Mac; Chinese scripts; front-facing single-speaker shots, large and small in frame.

Not yet tested: the local CUDA path on a Linux NVIDIA machine, English or other languages, side views, more than one face in frame, footage longer than a few minutes, dots.tts as the voice engine, MuseTalk as the lip engine.

Known issues:
- Mouth movement can be smaller than the speech calls for; in a blind comparison one reviewer marked it under-articulated ([benchmarks/2026-12-21-four-way.md](benchmarks/2026-12-21-four-way.md)).
- In short pauses the mouth does not always close; on a 20-second clip one reviewer failed it on pauses ([benchmarks/2026-12-22-two-way-20s.md](benchmarks/2026-12-22-two-way-20s.md)).
- The face check uses the same detector and size limits as the lip-sync model's own locator, but the two run different MediaPipe versions (local vs. GPU image), so a borderline frame can still pass the check and fail on the GPU. A face that is very small in the frame is the usual cause; shoot closer or crop first.
- QC compares chin colour with the source on points right on the chin. A dark, high collar that touches the chin can push that reading over the limit even when the shot looks fine: look at it and rerun with `--accept-qc`.

## Ethics and consent

Use only your own face and voice, or those of people who gave explicit permission for this use. Label published results as AI-generated or AI-edited, as most platforms require. Do not use this tool to impersonate anyone, deceive, defame or harass. The LatentSync 1.6 weights are licensed under CreativeML Open RAIL++-M, whose use restrictions (no unlawful use, no disinformation intended to harm, no defamation or harassment, among others) apply to you; see [THIRD_PARTY.md](THIRD_PARTY.md).

## Development

```sh
python3 -m unittest discover -s tests -v   # no GPU, no models; NumPy + OpenCV enable two more tests
```

Tests use stand-in backends to check segmenting, transcript comparison, retakes, face-check refusal, crop and paste-back, colour transplant sizes, QC thresholds, resolution and resuming. Model comparisons are in [BENCHMARK.md](BENCHMARK.md).

## License

Code: [Apache-2.0](LICENSE). Models and libraries keep their own licences: [THIRD_PARTY.md](THIRD_PARTY.md).
