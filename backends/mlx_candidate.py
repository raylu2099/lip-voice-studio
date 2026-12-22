"""Opt-in, offline Mandarin candidates. Model cache is provisioned separately."""
import os
from pathlib import Path
import sys
import tempfile

from dots_voice import read_task

REVISIONS = {
    "ming": "d0d1da6f627e4b3f20cc2db6ba4aee86d45343ad",
    "vox": "d52725898a0675703f7f9ddc5a4d1a3cdbb99032",
}


def generate(task):
    ref, ref_text, jobs = read_task(task)
    name = os.environ.get("LIP_VOICE_CANDIDATE")
    if name not in REVISIONS:
        raise ValueError("set LIP_VOICE_CANDIDATE to ming or vox")
    cache = Path(os.environ["LIP_VOICE_CACHE"]).expanduser()
    model_dir = cache / REVISIONS[name]
    if not cache.is_absolute() or not (model_dir / "model.safetensors").is_file():
        raise ValueError("missing local candidate weights")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import mlx.core as mx
    import numpy as np
    import soundfile as sf
    from mlx_audio.tts.utils import load_model

    mx.set_cache_limit(256 << 20)
    model = load_model(model_dir)
    for job in jobs:
        mx.random.seed(job["seed"])
        args = dict(text=job["text"], ref_audio=str(ref))
        if name == "ming":
            args.update(ref_text=ref_text, lang_code="zh", seed=job["seed"])
        # VoxCPM2 reference mode uses only the waveform. Do not concatenate
        # the reference transcript or give it a second copy of the waveform.
        parts = []
        rate = None
        for part in model.generate(**args):
            if part.sample_rate <= 0 or rate not in (None, part.sample_rate):
                raise ValueError("invalid or changing sample rate")
            rate = part.sample_rate
            samples = np.asarray(part.audio, dtype=np.float32).squeeze()
            if samples.ndim != 1 or not np.isfinite(samples).all():
                raise ValueError("expected finite mono audio")
            parts.append(samples)
        if not parts or not np.any(wave := np.concatenate(parts)):
            raise ValueError("no audible output")
        out = Path(job["out"])
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            staged = Path(tmp) / "speech.wav"
            sf.write(staged, wave, rate, subtype="PCM_16")
            staged.chmod(0o600)
            os.link(staged, out)
        print(f"Generated {len(wave) / rate:.3f} s", flush=True)
        mx.clear_cache()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python backends/mlx_candidate.py task.json")
    try:
        generate(Path(sys.argv[1]))
    except (ValueError, TypeError, RuntimeError, OSError, KeyError, ImportError) as exc:
        sys.exit(f"MLX candidate: {exc}")
