# Third-party code, models and licences

This repository contains only its own code (Apache-2.0). It does **not** redistribute any model weights or upstream demo media: each model below is downloaded from its original source at the pinned revision when you first run the tool, and stays under its own licence. Checked against the original pages on 2026-12-21; check them again before commercial use, because licences can change.

| Component | Used for | Licence | Source |
|---|---|---|---|
| LatentSync code (commit `a229c39`) | lip sync | Apache-2.0 | https://github.com/bytedance/LatentSync |
| **LatentSync 1.6 weights** (revision `c42c7e6`) | lip sync | **CreativeML Open RAIL++-M** (model card tag `openrail++`) — see below | https://huggingface.co/ByteDance/LatentSync-1.6 |
| Whisper tiny (`whisper/tiny.pt`, inside the LatentSync-1.6 repo) | audio features for LatentSync | MIT (OpenAI Whisper code and weights) | https://github.com/openai/whisper |
| sd-vae-ft-mse | LatentSync's image VAE | MIT | https://huggingface.co/stabilityai/sd-vae-ft-mse |
| GFPGAN code and `GFPGANv1.4.pth` (release v1.3.4) | mouth repair | Apache-2.0 (no separate licence is stated for the release weights) | https://github.com/TencentARC/GFPGAN |
| BasicSR | GFPGAN dependency | Apache-2.0 | https://github.com/XPixelGroup/BasicSR |
| facexlib | GFPGAN dependency | MIT; its README lists the original licences of each bundled component (detection, parsing: MIT; alignment: Apache-2.0; matting MODNet: CC 4.0; tracking SORT: GPL-3.0). It is installed only because the GFPGAN package imports it; mouth repair aligns faces with MediaPipe landmarks, so none of facexlib's model weights are downloaded or run. | https://github.com/xinntao/facexlib |
| MediaPipe | face landmarks (face check, crop, colour, QC, and LatentSync's face locator) | Apache-2.0 | https://github.com/google-ai-edge/mediapipe |
| Face Landmarker model `face_landmarker.task` (float16 v1) | same | Apache-2.0 (model card); the model card lists surveillance and identity recognition as out of scope | https://huggingface.co/litert-community/MediaPipe-FaceLandmarker |
| Qwen3-TTS-12Hz-1.7B-Base | voice clone (default) | Apache-2.0 | https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base |
| MLX conversion `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16` | same, on Apple Silicon | Apache-2.0 | https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16 |
| dots.tts SOAR | voice clone (alternative) | Apache-2.0; the model card asks not to use it for impersonation, fraud or disinformation | https://huggingface.co/dots-studio/dots.tts-soar |
| MLX conversion `appautomaton/dots-tts-mlx` | same, on Apple Silicon | Apache-2.0 | https://huggingface.co/appautomaton/dots-tts-mlx |
| mlx-speech | runs dots.tts | MIT | https://github.com/appautomaton/mlx-speech |
| Whisper large-v3-turbo | checking every voice take | MIT | https://huggingface.co/openai/whisper-large-v3-turbo |
| MLX conversion `mlx-community/whisper-large-v3-turbo` | same, on Apple Silicon | converted from the MIT model; the card states no licence of its own | https://huggingface.co/mlx-community/whisper-large-v3-turbo |
| CTranslate2 conversion `mobiuslabsgmbh/faster-whisper-large-v3-turbo` | same, on Linux | MIT | https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo |
| mlx-audio | runs Qwen3-TTS and Whisper on Apple Silicon | MIT | https://github.com/Blaizzy/mlx-audio |
| faster-whisper | runs Whisper on Linux | MIT | https://github.com/SYSTRAN/faster-whisper |
| pypinyin | pinyin comparison of Chinese transcripts | MIT | https://github.com/mozillazg/python-pinyin |
| FFmpeg | all audio and video work (called as a program) | LGPL-2.1+ or GPL depending on your build | https://ffmpeg.org/legal.html |

## Why Whisper large-v3-turbo for checking takes

Every take is transcribed and compared with the script, so the checker must be accurate in Chinese and English, run on the user's own machine (no audio leaves it), and have a licence that allows any use. Whisper large-v3-turbo is MIT-licensed open weights, handles both languages well, gives word timings (used to place pauses), and runs locally on Apple Silicon (mlx-audio) and on Linux (faster-whisper). Paid cloud speech APIs were not used. The script is never given to Whisper as a prompt, so the check cannot be biased toward the expected words.

## LatentSync 1.6 weights: CreativeML Open RAIL++-M

The model card on Hugging Face gives the licence only as the tag `openrail++`; the standard text of that licence is the CreativeML Open RAIL++-M License (for example as published with Stable Diffusion XL). In short:

- You may use, modify and redistribute the model, including commercially, and the licensor claims no rights in the outputs you generate; you are responsible for them.
- **Use-based restrictions (Attachment A)** apply to you and to anyone you pass the model or a derivative on to. They include: no use that breaks the law; no exploiting or harming minors; no generating or spreading verifiably false information to harm others; no generating personal information that can harm an individual; no defaming, disparaging or harassing others; no fully automated decisions that adversely affect someone's legal rights; no discrimination; no medical advice; no use in law enforcement or immigration decisions such as predicting crime.
- If you redistribute the weights or a fine-tuned version, you must include these restrictions as an enforceable provision in your own licence, give recipients a copy of the licence, and mark modified files.

This tool downloads the weights from ByteDance's repository at run time and does not redistribute them. If you fine-tune your own weights and share them, the obligations above apply to you.

## Only for the comparison recipe

`benchmarks/four_way_modal.py` downloads two other engines so the comparison in
`benchmarks/2026-12-21-four-way.md` can be repeated. They are not part of the tool,
nothing in `studio.py` uses them, and they are fetched only if you run that recipe.
Check each one's terms yourself before any other use:

| Component | Terms as stated by the source | Source |
|---|---|---|
| Wav2Lip code and `wav2lip_gan.pth` | the upstream README limits the code and models to personal, research and non-commercial use | https://github.com/Rudrabha/Wav2Lip |
| MuseTalk 1.5 code and weights | code MIT; read the model NOTICE and the commercial-use FAQ | https://github.com/TMElyralab/MuseTalk#commercial-use-faq |
| MuseTalk helpers: sd-vae-ft-mse, whisper-tiny, DWPose, BiSeNet face parsing, torchvision ResNet-18 | each under its own licence (MIT, MIT, Apache-2.0, MIT, BSD respectively, per their sources) | linked from `benchmarks/four_way_modal.py` |

## Not used

The upstream LatentSync code locates faces with InsightFace, whose bundled detection models are licensed for non-commercial research only. This project replaces that step with MediaPipe (`backends/latentsync_mediapipe.py`), so InsightFace models are not downloaded or used.
