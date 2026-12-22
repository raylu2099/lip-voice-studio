# Voice: clone, check, retake

`studio.py` drives three pieces, each a separate program so it can live in its own Python environment:

| Piece | Default | Option |
|---|---|---|
| voice backend | `backends/qwen_voice.py` (Qwen3-TTS 1.7B Base, MLX, Apple Silicon) | `--voice-backend`, `--voice-python` / `LVS_VOICE_PYTHON` |
| transcriber | `backends/asr_whisper.py` (Whisper large-v3-turbo) | `--asr-backend`, `--asr-python` / `LVS_ASR_PYTHON` (defaults to the voice Python) |
| checker | `lvs/text.py`, `lvs/voice.py` (standard library) | `--takes`, `--rounds`, `--min-similarity`, `--say` |

## How a script becomes speech

1. The script is split into segments: whole sentences up to 64 characters, never across a blank line (paragraph); an over-long sentence is cut at commas.
2. Numbers are written out as they are read (`2026年` → 二零二六年, `35%` → 百分之三十五, `2个` → 两个) before the text goes to the model. `--say 'WRITTEN=SPOKEN'` adds your own replacements, e.g. a homophone for a word the model mispronounces.
3. Each segment is read `--takes` times (default 3) with different seeds. Every take is trimmed, loudness-normalised and transcribed.
4. The transcript is compared with the script: Chinese character by character through toneless pinyin (so 在/再 do not fail a take), English word by word, numbers as whole numbers (增长3% heard as 8% fails; "2026" and "二零二六" match). A take fails on any wrong, missing or extra word, a similarity below `--min-similarity` (0.95), or a pause longer than 0.8 s where the script has no punctuation.
5. Segments without a passing take are read again with new seeds, up to `--rounds` (3). If one still fails, the run stops and prints what the model said; everything finished is kept for the next run.
6. In the best passing take, pauses the voice made at commas (0.25 s) and sentence ends (0.5 s) are lengthened to at least that; a missing sentence-end pause is added at the quietest point. `<#0.8#>` in the script asks for a pause of 0.8 s. Segments are joined with 0.5 s (sentence) or 0.8 s (paragraph) of silence, output 48 kHz mono.

Everything is cached in `OUTPUT.work/voice/`; `seg*/state.json` holds each take's transcript and score.

## Voice backend task format

```json
{"ref": "/abs/reference.wav", "ref_text": "what the reference says",
 "jobs": [{"text": "text to read", "seed": 13, "out": "/abs/new-file.wav"}]}
```

Write one mono WAV per job to `out` (which does not exist yet); exit non-zero on failure.

**Qwen3-TTS** (default): `mlx-audio==0.6.10`, `mlx==0.32.5`. The pinned MLX bf16 revision is downloaded on first use (about 4 GB); `LVS_OFFLINE=1` uses the cache only, `LVS_QWEN_MODEL` a local directory. The language follows the script (Chinese or English).

**dots.tts SOAR** (alternative, Mandarin): `--voice-backend backends/dots_voice.py` in an environment with `mlx-speech==0.6.0`, `mlx==0.32.5`, `numpy`, `soundfile`; int8 MLX weights at revision `120f555`, about 3.2 GB, or a local copy through `LIP_VOICE_DOTS_MODEL`.

`backends/mlx_candidate.py` runs VoxCPM2 or Ming 3.0 from a prepared cache (`LIP_VOICE_CACHE`, `LIP_VOICE_CANDIDATE=vox|ming`) for comparisons only.

## Transcriber

Apple Silicon: mlx-audio's Whisper port with `mlx-community/whisper-large-v3-turbo` (tokenizer and word-timing heads from `openai/whisper-large-v3-turbo`, pinned). Elsewhere: faster-whisper with `mobiuslabsgmbh/faster-whisper-large-v3-turbo`. Choose with `LVS_ASR_ENGINE=mlx|faster-whisper`, another model with `LVS_ASR_MODEL`. Chinese needs `pypinyin`. Audio never leaves the machine, and the script is not used as a prompt.

Task: `{"lang": "zh"|"en", "out": "/abs/result.json", "items": [{"wav": "/abs/16k.wav", "text": "segment script"}]}`; result: one `{"text", "words": [{"w", "s", "e"}], "pinyin": {char: pinyin}}` per item, same order.

Only use reference voices of people who agreed, and label published speech as AI-generated.
