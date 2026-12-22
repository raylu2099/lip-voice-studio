"""Opt-in MuseTalk v1.5 adapter for one prepared local CUDA shot."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import wave

from latentsync import env_path, jobs_from, number, run


def check_video_tail(rendered, audio):
    # Validate the unpadded worker result before studio can clone its last frame.
    with wave.open(str(audio), "rb") as wav:
        seconds = wav.getnframes() / wav.getframerate()
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
        "-select_streams", "v:0", "-count_frames", "-show_entries",
        "stream=r_frame_rate,avg_frame_rate,nb_read_frames", "-of", "csv=p=0",
        str(rendered)], check=False, capture_output=True, text=True, timeout=60)
    fields = probe.stdout.strip().split(",")
    if probe.returncode or len(fields) != 3 or fields[:2] != ["25/1", "25/1"]:
        raise ValueError("expected a 25 fps MuseTalk render")
    video_seconds = int(fields[2]) / 25
    if video_seconds + .021 < seconds:
        raise ValueError(f"MuseTalk video truncated ({video_seconds:.4f}s for {seconds:.4f}s audio)")


def execute(task):
    jobs = jobs_from(task)
    if len(jobs) != 1:
        raise ValueError("MuseTalk trials require exactly one shot")
    job = jobs[0]
    root = env_path("MUSETALK_ROOT")
    weights = "models/musetalkV15/unet.pth"
    config = "models/musetalkV15/musetalk.json"
    if not all((root / f).is_file() for f in ("scripts/inference.py", weights, config)):
        raise ValueError("missing local MuseTalk v15 checkout, config or UNet")

    # Upstream interpolates filenames into os.system and stores .pkl above
    # result_dir. Keep every such path inside a private, fresh, simple tree.
    with tempfile.TemporaryDirectory(prefix="muse-") as tmp:
        work = Path(tmp).resolve()
        if not re.fullmatch(r"[/A-Za-z0-9_.-]+", str(work)):
            raise ValueError("use a simple temporary directory for MuseTalk")
        video, audio = work / "face.mp4", work / "speech.wav"
        shutil.copyfile(job["video"], video)
        shutil.copyfile(job["audio"], audio)
        manifest = work / "input.json"
        manifest.write_text(json.dumps({"shot": {"video_path": str(video),
                                                "audio_path": str(audio),
                                                "result_name": "render.mp4"}}))
        # Only this adapter process sees the checkout's import paths.
        os.environ["PYTHONPATH"] = os.pathsep.join(map(str, (root, root / "musetalk/utils")))
        os.environ["HF_HUB_OFFLINE"] = "1"
        results = work / "results"
        run([sys.executable, "-m", "scripts.inference", "--version", "v15",
             "--use_float16", "--inference_config", str(manifest),
             "--result_dir", str(results), "--unet_model_path", weights,
             "--unet_config", config], cwd=root,
            timeout=number("MUSETALK_TIMEOUT", 180, 1, 900))
        # The pinned inference script catches some per-shot exceptions.
        rendered = results / "v15/render.mp4"
        if rendered.is_symlink() or not rendered.is_file() or not rendered.stat().st_size:
            raise ValueError("MuseTalk produced no output")
        run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist",
             "file,pipe", "-i", str(rendered), "-map", "0:v:0", "-map", "0:a:0",
             "-f", "null", "-"], cwd=work, timeout=60)
        check_video_tail(rendered, audio)
        with tempfile.TemporaryDirectory(dir=job["out"].parent) as staging:
            staged = Path(staging) / "verified.mp4"
            shutil.copyfile(rendered, staged)
            staged.chmod(0o600)
            os.link(staged, job["out"])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python backends/musetalk.py jobs.json")
    try:
        execute(Path(sys.argv[1]))
    except (ValueError, OSError, wave.Error, EOFError, subprocess.TimeoutExpired) as exc:
        sys.exit(f"MuseTalk: {exc}")
