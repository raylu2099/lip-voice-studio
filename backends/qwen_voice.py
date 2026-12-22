#!/usr/bin/env python3
"""Apple Silicon Qwen3-TTS voice-clone backend (mlx-audio) for one JSON task.

The pinned model revision is downloaded from Hugging Face on first use
(about 4 GB); set LVS_OFFLINE=1 to use the local cache only, or LVS_QWEN_MODEL
to a local model directory."""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import sys
import tempfile

from dots_voice import read_task

MODEL_ID = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
MODEL_REVISION = "a6eb4f68e4b056f1215157bb696209bc82a6db48"


def language(text: str) -> str:
    return "chinese" if any("\u4e00" <= c <= "\u9fff" for c in text) else "english"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    args = parser.parse_args()
    try:
        ref, ref_text, jobs = read_task(args.task)
        import mlx.core as mx
        import numpy as np
        import soundfile as sf
        from huggingface_hub import snapshot_download
        from mlx_audio.tts.utils import load_model

        mx.set_cache_limit(256 << 20)
        custom = os.environ.get("LVS_QWEN_MODEL") or os.environ.get("LIP_VOICE_QWEN_MODEL")
        model_path = Path(custom).expanduser() if custom else Path(snapshot_download(
            MODEL_ID, revision=MODEL_REVISION, local_files_only=os.environ.get("LVS_OFFLINE") == "1"))
        if not model_path.is_dir():
            raise ValueError("LVS_QWEN_MODEL must be a local model directory")
        for job in jobs:
            model = load_model(model_path)
            tokenizer = model.speech_tokenizer
            decode = tokenizer.decode

            def release_talker(codes):
                # Keep the 16 GiB machine below its peak during waveform decode.
                mx.eval(codes)
                model.talker = None
                gc.collect()
                mx.clear_cache()
                return decode(codes)

            tokenizer.decode = release_talker
            try:
                mx.random.seed(job["seed"])
                frames = []
                rate = 0
                for part in model.generate(
                    text=job["text"], ref_audio=str(ref), ref_text=ref_text,
                    lang_code=language(job["text"]), split_pattern="\n\n\n",
                ):
                    frames.append(np.asarray(part.audio, dtype=np.float32).reshape(-1))
                    rate = part.sample_rate
            finally:
                tokenizer.decode = decode
            del model, tokenizer, decode
            gc.collect()
            mx.clear_cache()
            wave = np.concatenate(frames)
            if rate <= 0 or not wave.size or not np.isfinite(wave).all() or not np.any(wave):
                raise ValueError("model produced an invalid or silent waveform")
            out = Path(job["out"])
            with tempfile.NamedTemporaryFile(suffix=".wav", dir=out.parent, delete=False) as handle:
                tmp = Path(handle.name)
            try:
                sf.write(tmp, wave, rate, subtype="PCM_16")
                os.link(tmp, out)
            finally:
                tmp.unlink(missing_ok=True)
            print(f"Generated {len(wave) / rate:.2f} s", flush=True)
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, ImportError) as exc:
        print(f"qwen voice: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
