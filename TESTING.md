# Testing

## Automated (CI, no GPU, no models)

```sh
python3 studio.py doctor
python3 -m unittest discover -s tests -v
```

58 tests. FFmpeg generates test pictures and tones in a temporary folder; the voice, transcriber, lip-sync and face tools are replaced by small stand-in scripts, so the tests check the pipeline, not model quality:

- segmenting (paragraphs, sentence packing, comma cuts, English), pause planning, number reading;
- transcript comparison: exact, wrong number, Arabic digits in the transcript, numbers split over several transcript words, homophones through pinyin, missing words;
- retakes: a take misread in round 1 is retaken in round 2; a segment that never reads right stops the run with the transcript;
- resuming: the same command after a failed lip-sync step reuses the finished speech;
- face check refusal before the paid step; small-face crop and paste-back; colour transplant keeps frame size and matches skin tone (synthetic landmarks, needs NumPy + OpenCV);
- QC thresholds, QC failure blocks export (exit 4) unless `--accept-qc`;
- resolution kept (1080×1920 in, 1080×1920 out), 25 fps, 48 kHz speech, original sound replaced;
- truncated, timed-out, failed and unchanged (pass-through) lip-sync results, silent audio, existing outputs, remote inputs.

## Real models (2026-12-21)

**Voice, Apple Silicon (Mac mini M4, 16 GB).** Reference: 9.7 s of macOS system Mandarin speech (synthetic, no real person). Script: two paragraphs with a year and a percentage (`2026年`, `35%`). Qwen3-TTS bf16 read each of the 2 segments 3 times; Whisper large-v3-turbo transcribed every take. One take that said 测试导 instead of 测试稿 was rejected; the best passing take of each segment had similarity 1.0. Result: 10.49 s, 48 kHz mono. About 10 s of generation and transcription per take.

Found and fixed during this run: the MLX Whisper conversion ships no tokenizer (now taken from `openai/whisper-large-v3-turbo`), Whisper splits numbers over several words (`20` `26` `年`), and a missing `pypinyin` silently disabled the homophone check (now an error).

**End to end, lip sync on Modal (L40S).** Source: LatentSync's public `assets/demo2_video.mp4` (1080×1920, 25 fps; the face is about a quarter of the frame wide, so it was cropped to 540×1272 and enlarged for the model). Speech: the 10.49 s voice result above. Face check: 263/263 frames with a face. Lip sync 103 s + mouth repair 11 s, 134.5 s of GPU time; 380 s wall time for the first call including the image build (one earlier build failed because the slim image had no `curl`, fixed). Colour match, QC and export on an M4 Mac mini: 26 s. Output 1080×1920, 25 fps, 10.56 s, 48 kHz; QC passed with no warnings (mouth sharpness 2.14 vs 2.15 in the source, background change 0.01, cheek and forehead colour within 0.15). Upper face identical to the source frame for frame (mean difference 1.1/255 at offset 0, 5.7 at one frame off). GPU cost at the published L40S rate is about $0.07 per run plus the one-time image build.

Not yet run: the local CUDA path on a Linux NVIDIA machine, an English script.
