"""LatentSync 1.6 + GFPGAN mouth repair, on a local CUDA GPU or the user's own Modal account.
Reads the single-shot jobs JSON written by studio.py and publishes outputs only when all succeed."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
from contextlib import ExitStack

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def env_path(key, fallback=None):
    value = os.environ.get(key, fallback)
    if not value:
        raise ValueError(f"{key} is required")
    return Path(value).expanduser().resolve()


def path(value, suffix, *, output=False):
    if not isinstance(value, str) or not value:
        raise ValueError(f"expected an absolute {suffix} path")
    p = Path(value)
    if not p.is_absolute() or p.suffix.lower() != suffix:
        raise ValueError(f"expected an absolute {suffix} path")
    if output:
        if p.exists() or p.is_symlink():
            raise ValueError("refusing to overwrite an existing output")
        if not p.parent.is_dir():
            raise ValueError("output directory must already exist")
    elif not p.is_file() or p.stat().st_size == 0:
        raise ValueError("input missing or empty")
    return p.resolve()


def jobs_from(task):
    if task.stat().st_size > 262_144:
        raise ValueError("task JSON too large")
    jobs = json.loads(task.read_text(encoding="utf-8"))
    if not isinstance(jobs, list) or not 1 <= len(jobs) <= 64:
        raise ValueError("provide 1–64 jobs")
    results = []
    for job in jobs:
        if not isinstance(job, dict) or set(job) != {"id", "video", "audio", "out"}:
            raise ValueError("job needs exactly id, video, audio and out")
        identifier = job["id"]
        if not isinstance(identifier, str) or not ID.fullmatch(identifier):
            raise ValueError("invalid job identifier")
        results.append({
            "id": identifier,
            "video": path(job["video"], ".mp4"),
            "audio": path(job["audio"], ".wav"),
            "out": path(job["out"], ".mp4", output=True),
        })
    if len({j["id"].lower() for j in results}) != len(results):
        raise ValueError("duplicated identifier")
    if len({j["out"] for j in results}) != len(results):
        raise ValueError("duplicated output")
    return results


def number(key, default, lower, upper):
    n = int(os.environ.get(key, default))
    if not lower <= n <= upper:
        raise ValueError(f"{key} must be in [{lower}, {upper}]")
    return n


def run(argv, *, cwd, timeout, env=None):
    p = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        status = p.wait(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        try:
            os.killpg(p.pid, signal.SIGINT)
            p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        except ProcessLookupError:
            p.wait()
        raise
    if status:
        raise ValueError(f"inference worker exited with code {status}")


REPO = Path(__file__).resolve().parents[1]


def guidance():
    """LatentSync classifier-free guidance (LVS_GUIDANCE, default 1.5; higher follows the audio harder)."""
    value = float(os.environ.get("LVS_GUIDANCE", "1.5"))
    if not 1.0 <= value <= 4.0:
        raise ValueError("LVS_GUIDANCE must be between 1.0 and 4.0")
    return value


def cuda(jobs, work):
    """Local NVIDIA GPU: run cloud/latentsync_batch.py inside a LatentSync checkout."""
    checkout = env_path("LATENTSYNC_ROOT")
    checkpoint = env_path("LATENTSYNC_CKPT", str(checkout / "checkpoints/latentsync_unet.pt"))
    if not all(p.is_file() for p in (checkout / "scripts/inference.py", checkpoint)):
        raise ValueError("LatentSync checkout or 1.6 checkpoint missing (see backends/lip.md)")
    env = dict(os.environ, LVS_LATENTSYNC=str(checkout))
    fix = os.environ.get("LVS_NO_FIX") != "1"
    if fix:
        for key in ("LVS_GFPGAN", "LVS_LANDMARKER"):
            if not Path(os.environ.get(key, "")).is_file():
                raise ValueError(f"{key} must point to the downloaded file (or set LVS_NO_FIX=1)")
    command = [os.environ.get("LATENTSYNC_PYTHON", sys.executable), str(REPO / "cloud/latentsync_batch.py"),
               str(work / "jobs.json"), "--ckpt", str(checkpoint),
               "--config", os.environ.get("LATENTSYNC_CONFIG", "configs/unet/stage2_512.yaml"),
               "--steps", str(number("LVS_STEPS", 20, 1, 100)), "--seed", str(number("LVS_SEED", 1247, 0, 2**32 - 1)),
               "--guidance", str(guidance())]
    if os.environ.get("LVS_DEEPCACHE", "1") == "1":
        command.append("--deepcache")
    if not fix:
        command.append("--no-fix")
    (work / "jobs.json").write_text(json.dumps(jobs, default=str), encoding="utf-8")
    run(command, cwd=checkout, timeout=number("LVS_LIP_TIMEOUT", 1500, 20, 3600), env=env)


def modal(jobs, work):
    """The user's own Modal account, through modal_app.py in this repository."""
    if os.environ.get("LVS_ALLOW_UPLOAD") != "1":
        raise ValueError("Modal uploads the video and audio and bills your account; set LVS_ALLOW_UPLOAD=1 to opt in")
    app = env_path("LVS_MODAL_APP", str(REPO / "modal_app.py"))
    if not app.is_file():
        raise ValueError("Modal entrypoint is missing")
    task = work / "jobs.json"
    task.write_text(json.dumps(jobs, default=str), encoding="utf-8")
    cli = os.environ.get("LVS_MODAL_EXECUTABLE", "modal")
    run([cli, "run", str(app), "--jobs", str(task)], cwd=app.parent,
        timeout=number("LVS_LIP_TIMEOUT", 2400, 20, 3600))


def execute(task):
    jobs = jobs_from(task)
    worker = {"cuda": cuda, "modal": modal}.get(os.environ.get("LVS_LIP_MODE", "cuda"))
    if worker is None:
        raise ValueError("LVS_LIP_MODE must be cuda or modal")
    with ExitStack() as stack:
        work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="lip-sync-")))
        staging = []
        for job in jobs:
            directory = Path(stack.enter_context(tempfile.TemporaryDirectory(
                prefix=".lip-sync-", dir=job["out"].parent,
            )))
            staging.append({**job, "out": directory / "output.mp4"})
        worker(staging, work)
        for job in staging:
            output = job["out"]
            if output.is_symlink() or not output.is_file() or output.stat().st_size == 0:
                raise ValueError(f"worker did not produce {job['id']}")
        published = []
        try:
            for i, original in enumerate(jobs):
                os.link(staging[i]["out"], original["out"])
                published.append((staging[i]["out"], original["out"]))
        except OSError:
            for temporary, output in published:
                if os.path.samestat(temporary.stat(), output.stat()):
                    output.unlink()
            raise
    print(f"LatentSync outputs ready: {len(jobs)}")


def main():
    if len(sys.argv) != 2:
        print("Usage: python backends/latentsync.py /path/to/jobs.json", file=sys.stderr)
        return 2
    try:
        execute(Path(sys.argv[1]))
        return 0
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"LatentSync: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
