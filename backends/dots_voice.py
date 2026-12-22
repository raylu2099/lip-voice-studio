#!/usr/bin/env python3
"""Local Apple Silicon dots.tts SOAR adapter for a single JSON voice job."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile


SOAR_INT8_REVISION = "120f555ed6dfeacdacb93258ddea3bd729c068eb"


def read_task(path: Path) -> tuple[Path, str, list[dict]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    ref = Path(obj["ref"])
    ref_text = obj["ref_text"]
    jobs = obj["jobs"]
    if not ref.is_absolute() or not ref.is_file() or ref.suffix.lower() != ".wav":
        raise ValueError("ref must be an absolute path to an existing WAV file")
    if not isinstance(ref_text, str) or not ref_text.strip() or not isinstance(jobs, list) or not jobs:
        raise ValueError("ref_text and jobs must be nonempty")
    seen = {ref.resolve()}
    for job in jobs:
        out = Path(job["out"])
        text, seed = job["text"], job["seed"]
        if (not out.is_absolute() or out.suffix.lower() != ".wav" or not out.parent.is_dir()
                or out.resolve() in seen or out.exists() or out.is_symlink()):
            raise ValueError("each out must be a unique, new absolute WAV path")
        if not isinstance(text, str) or not text.strip() or type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("each job needs nonempty text and a seed between 0 and 2^32-1")
        seen.add(out.resolve())
    return ref, ref_text, jobs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    args = parser.parse_args()
    try:
        ref, ref_text, jobs = read_task(args.task)
        import mlx.core as mx
        from mlx_speech import tts
        import numpy as np
        import soundfile as sf

        mx.set_cache_limit(256 << 20)
        override = os.environ.get("LIP_VOICE_DOTS_MODEL")
        model = tts.load(override) if override else tts.load("dots-tts-soar", revision=SOAR_INT8_REVISION)
        for job in jobs:
            out = Path(job["out"])
            sample = model.generate(
                job["text"], reference_audio=str(ref), reference_text=ref_text,
                language="zh", max_audio_patches=512, solver_steps=16, seed=job["seed"],
            )
            wave = np.asarray(sample.waveform, dtype=np.float32).squeeze()
            if wave.ndim != 1 or len(wave) == 0 or not np.isfinite(wave).all() or not np.any(wave):
                raise ValueError("model produced an invalid or silent waveform")
            with tempfile.NamedTemporaryFile(suffix=".wav", dir=out.parent, delete=False) as handle:
                tmp = Path(handle.name)
            try:
                sf.write(tmp, wave, sample.sample_rate, subtype="PCM_16")
                os.link(tmp, out)
            finally:
                tmp.unlink(missing_ok=True)
            mx.clear_cache()
            print(f"Generated {len(wave) / sample.sample_rate:.2f} s", flush=True)
    except (OSError, TypeError, ValueError, KeyError, ImportError) as exc:
        print(f"dots voice: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
