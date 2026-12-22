#!/usr/bin/env python3
"""lip-voice-studio: make a talking-head shot say a new script in a cloned voice.

  studio.py run   --face FACE.mp4 --ref REF.wav --ref-text REF.txt --script NEW.txt --output OUT.mp4
  studio.py clone --ref REF.wav --ref-text REF.txt --script NEW.txt --output OUT.wav
  studio.py sync  --face FACE.mp4 --audio SPEECH.wav --output OUT.mp4
  studio.py doctor [--models all]

run = clone + sync. Voice: the script is read segment by segment, several takes
each; every take is transcribed and must match the script (pinyin for Chinese,
whole-number comparison) before it is used; only failed segments are retaken;
pauses at punctuation are lengthened. Video: every frame must contain a face;
small faces are cropped and enlarged for the model; LatentSync 1.6 + GFPGAN
mouth repair change the mouth; only the lower face of the render is kept,
colour-matched to the source on YUV planes; a QC step compares the result with
the source and refuses to export a visibly worse shot. Output keeps the source
resolution.

Intermediate files live in OUTPUT.work/. If a run stops, run the same command
again: finished steps (voice takes, the paid GPU render) are reused.
Only use faces and voices of people who agreed, and label the result as AI-generated.
"""
import argparse
from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import urllib.request
import wave

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from lvs import rules  # noqa: E402
from lvs import voice as voice_stage  # noqa: E402

VOICE = ROOT / "backends/qwen_voice.py"
ASR = ROOT / "backends/asr_whisper.py"
LIP = ROOT / "backends/latentsync.py"
FACE_TOOL = ROOT / "lvs/face_tool.py"
FPS = 25
MAX_BYTES = 1024 * 1024 * 1024
MEDIA_LIMIT = 900
LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")
LANDMARKER_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
CACHE = Path(os.getenv("LVS_CACHE", Path.home() / ".cache/lip-voice-studio"))
EXIT_QC = 4


class StudioError(Exception):
    pass


class QCFailed(StudioError):
    pass


def say(msg):
    print(msg, file=sys.stderr, flush=True)


def call(args, label, timeout):
    try:
        p = subprocess.Popen([str(x) for x in args], stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, start_new_session=True)
    except OSError as exc:
        raise StudioError(f"{label} could not start: {exc.strerror}") from exc
    try:
        stdout, stderr = p.communicate(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        try:
            os.killpg(p.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            p.communicate(timeout=12)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.communicate()
        if isinstance(exc, KeyboardInterrupt):
            raise
        raise StudioError(f"{label} timed out ({timeout}s)") from exc
    if p.returncode:
        # Bounded diagnostics. Never echo the script text.
        msg = (stderr or stdout).strip()[-900:]
        raise StudioError(f"{label} exited {p.returncode}" + (f": {msg}" if msg else ""))
    return stdout


def local(path):
    path = Path(path).expanduser()
    if not path.is_file():
        raise StudioError(f"expected local file: {path.name}")
    return path.resolve()


def probe(path):
    return json.loads(call(["ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe", "-show_entries",
                            "format=duration:stream=codec_type,duration,width,height,r_frame_rate,sample_rate",
                            "-of", "json", local(path)], "ffprobe", 30))


def media(path, kind):
    doc = probe(path)
    ss = [s for s in doc.get("streams", []) if s.get("codec_type") == kind]
    if not ss:
        raise StudioError(f"no {kind} stream in {Path(path).name}")
    for raw in (ss[0].get("duration"), doc.get("format", {}).get("duration")):
        try:
            duration = float(raw)
        except (ValueError, TypeError):
            continue
        if math.isfinite(duration) and duration > 0:
            return duration
    raise StudioError(f"no valid {kind} duration in {Path(path).name}")


def video_size(path):
    s = next((s for s in probe(path).get("streams", []) if s.get("codec_type") == "video"), None)
    if not s:
        raise StudioError(f"no video stream in {Path(path).name}")
    return int(s["width"]), int(s["height"])


def ff(*args):
    safe = [v for x in args for v in (("-protocol_whitelist", "file,pipe", "-i") if x == "-i" else (x,))]
    return call(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *safe], "ffmpeg", MEDIA_LIMIT)


def capture_speech(src, dest, rate=48000):
    ff("-i", local(src), "-map", "0:a:0", "-vn", "-map_metadata", "-1",
       "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", dest)


def reject_silence(path):
    """Cheap hard floor; not VAD, transcription or speaker verification."""
    with wave.open(str(path), "rb") as w:
        block = max(1, w.getframerate() * 30 // 1000)
        above = 0
        while data := w.readframes(block):
            frames = array("h", data)
            if sys.byteorder != "little":
                frames.byteswap()
            if len(frames) == block and sum(x * x for x in frames) >= len(frames) * 40 ** 2:
                above += 1
                if above >= 2:
                    return
            else:
                above = 0
    raise StudioError("silent or near-silent speech; no usable audio above the signal floor")


def frame_hashes(path):
    result = ff("-i", path, "-map", "0:v:0", "-an", "-sn", "-dn",
                "-vf", f"fps={FPS},scale=128:128:flags=area,format=yuv420p", "-f", "framehash", "-")
    return [line.rsplit(",", 1)[-1].strip() for line in result.splitlines() if line and not line.startswith("#")]


def reject_exact_passthrough(ready, rendered):
    """Compare decoded frames, not container bytes. Never claims lip accuracy."""
    source, result = frame_hashes(ready), frame_hashes(rendered)
    common = min(len(source), len(result))
    if common >= 2 and source[:common] == result[:common]:
        raise StudioError("unchanged video frames: lip backend returned the source without making visible changes")


def output_check(path, suffix):
    out = Path(path).expanduser().absolute()
    if out.suffix.lower() != suffix:
        raise StudioError(f"output must end in {suffix}")
    if out.exists() or out.is_symlink():
        raise StudioError(f"output already exists: {out.name}")
    if not out.parent.is_dir():
        raise StudioError("output parent is not a directory")
    return out


def publish(tmp, output):
    """Hard-link the finished file into place; never overwrites, even if another
    process creates the output meanwhile."""
    tmp.chmod(0o600)
    try:
        os.link(tmp, output)
    except FileExistsError as exc:
        raise StudioError("output already exists") from exc


def read_text(path, label, limit=65536):
    p = local(path)
    if p.stat().st_size > limit:
        raise StudioError(f"{label} is too long; split it into several shots")
    s = p.read_text(encoding="utf-8-sig").strip()
    if not s:
        raise StudioError(f"empty {label}")
    return s


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def key_of(*parts):
    return hashlib.sha256(json.dumps([str(p) for p in parts]).encode()).hexdigest()[:16]


class Stage:
    """Resumable step: skipped when its output exists and was made from the same inputs."""

    def __init__(self, work):
        self.work = work

    def done(self, name, key, *outputs):
        marker = self.work / f"{name}.key"
        return marker.is_file() and marker.read_text() == key and all(Path(o).is_file() for o in outputs)

    def mark(self, name, key):
        (self.work / f"{name}.key").write_text(key)

    def json(self, name, data=None):
        p = self.work / f"{name}.json"
        if data is None:
            return json.loads(p.read_text())
        p.write_text(json.dumps(data, ensure_ascii=False, indent=1))
        return data


def landmarker(arg):
    if arg:
        return local(arg)
    path = CACHE / "face_landmarker.task"
    if path.is_file() and sha(path) == LANDMARKER_SHA256:
        return path
    say("downloading MediaPipe face_landmarker.task (3.6 MB, Apache-2.0) ...")
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(LANDMARKER_URL, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    if sha(tmp) != LANDMARKER_SHA256:
        tmp.unlink()
        raise StudioError("face_landmarker.task checksum mismatch; download aborted")
    tmp.replace(path)
    return path


def face_tool(a, *args):
    out = call([a.face_python, a.face_tool, *args], "face tool", a.timeout)
    try:
        return json.loads(out.strip().splitlines()[-1])
    except (IndexError, ValueError) as exc:
        raise StudioError("face tool returned no result") from exc


# ------------------------------------------------------------------ voice
def do_voice(a, st):
    ref = local(a.reference)
    transcript = read_text(a.reference_text, "reference transcript", 8192)
    script = read_text(a.text, "script")
    if media(ref, "audio") > 60:
        raise StudioError("reference exceeds 60 seconds; pick a clean 5–20 second excerpt")
    replace = {}
    for item in a.say or []:
        if "=" not in item:
            raise StudioError("--say expects WRITTEN=SPOKEN")
        k, v = item.split("=", 1)
        replace[k] = v
    key = key_of(sha(ref), transcript, script, sha(local(a.voice_backend)), a.seed, a.takes, a.rounds,
                 a.min_similarity, a.reference_rate, sorted(replace.items()))
    speech = st.work / "speech.wav"
    if st.done("voice", key, speech):
        say("voice: reusing finished speech")
        return speech, key, st.json("voice")
    norm = st.work / "reference.wav"
    capture_speech(ref, norm, rate=a.reference_rate)
    report = voice_stage.make(
        ref=norm, ref_text=transcript, script=script, work=st.work / "voice", out=speech,
        voice_python=a.voice_python, voice_backend=local(a.voice_backend),
        asr_python=a.asr_python or a.voice_python, asr_backend=local(a.asr_backend),
        call=call, ff=ff, seed=a.seed, takes=a.takes, rounds=a.rounds, min_sim=a.min_similarity,
        replace=replace, timeout=a.timeout, log=say)
    reject_silence(speech)
    seconds = media(speech, "audio")
    if seconds > a.max_seconds:
        raise StudioError(f"speech is {seconds:.1f}s, over --max-seconds {a.max_seconds:g}; split the script")
    st.json("voice", report)
    st.mark("voice", key)
    return speech, key, report


# ------------------------------------------------------------------ video
def do_sync(a, speech, speech_key, st):
    source = local(a.video)
    if source.stat().st_size > MAX_BYTES:
        raise StudioError("source exceeds 1 GiB; trim the shot first")
    reject_silence(speech)
    length, base = media(speech, "audio"), media(source, "video")
    if length > a.max_seconds:
        raise StudioError(f"audio exceeds {a.max_seconds:g} seconds; split the shot")
    if base - a.start + 0.05 < length and not a.loop_video:
        raise StudioError("source video is shorter than the speech; use a longer shot or opt in to --loop-video")
    src_w, src_h = video_size(source)
    want = (src_w // 2 * 2, src_h // 2 * 2)

    # 1. the source at 25 fps, original resolution, trimmed to the speech
    ready = st.work / "source25.mp4"
    k_ready = key_of(sha(source), a.start, round(length, 4), a.loop_video)
    if not st.done("source", k_ready, ready):
        extend = ("-stream_loop", "-1") if a.loop_video else ()
        ff(*extend, "-ss", f"{a.start:.3f}", "-i", source, "-map", "0:v:0", "-an", "-sn", "-dn",
           "-map_metadata", "-1", "-map_chapters", "-1", "-t", f"{length + 1 / FPS:.6f}",
           "-vf", f"fps={FPS},scale={want[0]}:{want[1]}", "-c:v", "libx264", "-crf", "12",
           "-preset", "fast", "-pix_fmt", "yuv420p", ready)
        st.mark("source", k_ready)

    # 2. a face in every frame; small faces cropped and enlarged
    lmk = landmarker(a.landmarker)
    k_face = key_of(k_ready, a.no_crop)
    lip_in = st.work / "lip-input.mp4"
    if st.done("face", k_face, lip_in):
        face = st.json("face")
    else:
        say("face check: locating the face in every frame ...")
        full = face_tool(a, "check", ready, lmk)
        crop = None if a.no_crop or not full.get("n") or full["n"] == full.get("bad") else \
            rules.crop_box(full["box"], *want)
        if crop:
            ff("-i", ready, "-vf", f"crop={crop[2]}:{crop[3]}:{crop[0]}:{crop[1]},scale={want[0]}:{want[1]}:flags=lanczos",
               "-c:v", "libx264", "-crf", "12", "-preset", "fast", "-pix_fmt", "yuv420p", lip_in)
            used = face_tool(a, "check", lip_in, lmk)
        else:
            shutil.copyfile(ready, lip_in)
            used = full
        why = rules.face_check_verdict(used)
        if why:
            lip_in.unlink(missing_ok=True)
            raise StudioError(f"face check failed: {why}" + (" (after enlarging the face crop)" if crop else ""))
        face = st.json("face", {"crop": crop, "full_frame": full, "sent": used})
        st.mark("face", k_face)
        say("face check: passed" + (f", face is small so crop {crop} is enlarged for the model" if crop else ""))
    crop = face["crop"]

    # 3. lip sync (+ mouth repair) on the GPU backend; the paid step, cached
    lips_audio = st.work / "speech16k.wav"
    capture_speech(speech, lips_audio, rate=16000)
    rendered = st.work / "rendered.mp4"
    env_keys = ("LVS_LIP_MODE", "LVS_MODAL_CKPT", "LATENTSYNC_CKPT", "LVS_STEPS", "LVS_SEED", "LVS_NO_FIX", "LVS_GUIDANCE")
    k_lip = key_of(k_face, speech_key, sha(local(a.lip_backend)), *[os.getenv(k, "") for k in env_keys])
    if not st.done("lip", k_lip, rendered):
        rendered.unlink(missing_ok=True)
        job = st.work / "lip-task.json"
        job.write_text(json.dumps([{"id": "shot", "video": str(lip_in), "audio": str(lips_audio),
                                    "out": str(rendered)}]), encoding="utf-8")
        say("lip sync: running the lip-sync backend (GPU) ...")
        call([a.lip_python, local(a.lip_backend), job], "lip backend", a.timeout)
        if not rendered.is_file():
            raise StudioError("lip backend finished without writing a video")
        picture = media(rendered, "video")
        if picture + 0.11 < length:
            rendered.unlink()
            raise StudioError(f"lip backend returned truncated video ({picture:.3f}s for {length:.3f}s audio)")
        try:
            reject_exact_passthrough(lip_in, rendered)
        except StudioError:
            rendered.unlink()
            raise
        st.mark("lip", k_lip)
    else:
        say("lip sync: reusing the finished render")

    # 4. keep only the lower face of the render, colour-matched, at source size
    restored = st.work / "restored.mp4"
    if not st.done("restore", k_lip, restored):
        say("restore: transplanting the lower face onto the source frames ...")
        face_tool(a, "restore", ready, rendered, restored, lmk, *(["--crop", ",".join(map(str, crop))] if crop else []))
        st.mark("restore", k_lip)

    # 5. QC against the source footage
    if st.done("qc", k_lip, st.work / "qc.json"):
        qc = st.json("qc")
    else:
        say("qc: comparing skin, background, mouth with the source ...")
        metrics = face_tool(a, "qc", ready, restored, lmk, *(["--crop", ",".join(map(str, crop))] if crop else []))
        bad, warn = rules.judge(metrics)
        qc = st.json("qc", {"metrics": metrics, "failures": bad, "warnings": warn})
        st.mark("qc", k_lip)
    for w in qc["warnings"]:
        say("qc warning: " + w)
    if qc["failures"] and not a.accept_qc:
        raise QCFailed("QC failed: " + "; ".join(qc["failures"]) +
                       f". Compare {restored} with {ready}; if it looks right, rerun with --accept-qc")

    # 6. our own speech, exact length; video stream copied (no further generation loss)
    final = st.work / "export.mp4"
    final.unlink(missing_ok=True)
    ff("-i", restored, "-i", speech, "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "-1",
       "-map_chapters", "-1", "-t", f"{length:.6f}", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
       "-movflags", "+faststart", final)
    for kind in ("audio", "video"):
        if abs(media(final, kind) - length) > 0.11:
            raise StudioError("output audio/video duration does not match the speech")
    if video_size(final) != want:
        raise StudioError(f"output size {video_size(final)} differs from the source {want}")
    ff("-xerror", "-i", final, "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-")
    return final, {"width": want[0], "height": want[1], "crop": crop, "qc": qc}


# ------------------------------------------------------------------ doctor
def probe_python(interpreter, modules):
    code = ("import importlib.util as u, sys; "
            f"sys.exit(not all(u.find_spec(m) for m in {tuple(modules)!r}))")
    try:
        call([interpreter, "-c", code], "model preflight", 30)
        return True
    except StudioError:
        return False


def model_doctor(selection):
    want = {"voice", "asr", "face", "lip"} if selection == "all" else {selection}
    vpy = os.getenv("LVS_VOICE_PYTHON", os.getenv("LIP_VOICE_PYTHON", sys.executable))
    r = {}
    if "voice" in want:
        r["voice"] = {"python": vpy, "ready": probe_python(vpy, ["mlx_audio", "soundfile", "numpy"]) or
                      probe_python(vpy, ["mlx_speech", "soundfile", "numpy"])}
    if "asr" in want:
        apy = os.getenv("LVS_ASR_PYTHON", vpy)
        r["asr"] = {"python": apy, "ready": (probe_python(apy, ["mlx_audio"]) or probe_python(apy, ["faster_whisper"]))
                    and probe_python(apy, ["pypinyin"])}
    if "face" in want:
        fpy = os.getenv("LVS_FACE_PYTHON", sys.executable)
        r["face"] = {"python": fpy, "ready": probe_python(fpy, ["cv2", "numpy", "mediapipe"])}
    if "lip" in want:
        mode = os.getenv("LVS_LIP_MODE", "cuda")
        if mode == "modal":
            cli = bool(shutil.which(os.getenv("LVS_MODAL_EXECUTABLE", "modal")))
            consent = os.getenv("LVS_ALLOW_UPLOAD") == "1"
            r["lip"] = {"mode": "modal", "cli": cli, "upload_opt_in": consent, "ready": cli and consent,
                        "cloud_auth_tested": False}
        elif mode == "cuda":
            root = os.getenv("LATENTSYNC_ROOT")
            root = Path(root).expanduser() if root else None
            ckpt = Path(os.getenv("LATENTSYNC_CKPT", str(root / "checkpoints/latentsync_unet.pt") if root else ""))
            assets = bool(root and (root / "scripts/inference.py").is_file() and ckpt.is_file())
            py = os.getenv("LATENTSYNC_PYTHON", sys.executable)
            cuda = assets and probe_python(py, ["torch", "gfpgan", "mediapipe"]) and \
                subprocess.run([py, "-c", "import torch,sys;sys.exit(not torch.cuda.is_available())"],
                               capture_output=True).returncode == 0
            r["lip"] = {"mode": "cuda", "assets": assets, "cuda": cuda, "ready": assets and cuda}
        else:
            r["lip"] = {"mode": mode, "ready": False, "reason": "LVS_LIP_MODE must be cuda or modal"}
    return r


# ------------------------------------------------------------------ CLI
def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cmd = p.add_subparsers(dest="mode", required=True)
    doc = cmd.add_parser("doctor", help="check tools; --models also checks model environments (no inference)")
    doc.add_argument("--models", choices=("voice", "asr", "face", "lip", "all"))
    for mode in ("run", "clone", "sync"):
        x = cmd.add_parser(mode)
        x.add_argument("--output", required=True, type=Path)
        x.add_argument("--work", type=Path, help="work folder (default: OUTPUT.work); rerun resumes from it")
        x.add_argument("--keep-work", action="store_true", help="keep the work folder after success")
        x.add_argument("--timeout", type=int, default=3600, help="seconds allowed for each backend call")
        x.add_argument("--max-seconds", type=float, default=120, help="longest speech accepted")
        if mode != "sync":
            x.add_argument("--ref", "--reference", dest="reference", required=True, type=Path,
                           help="5–20 s of clean speech by the same person")
            x.add_argument("--ref-text", "--reference-text", dest="reference_text", required=True, type=Path,
                           help="exact transcript of the reference audio")
            x.add_argument("--script", "--text", dest="text", required=True, type=Path, help="new script (UTF-8)")
            x.add_argument("--reference-rate", type=int, choices=(16000, 24000, 44100, 48000), default=24000,
                           help="sample rate of the reference sent to the voice model")
            x.add_argument("--seed", type=int, default=13)
            x.add_argument("--takes", type=int, default=3, help="takes per segment per round")
            x.add_argument("--rounds", type=int, default=3, help="retake rounds for segments that fail")
            x.add_argument("--min-similarity", type=float, default=0.95,
                           help="transcript similarity a take needs (besides having no wrong/missing words)")
            x.add_argument("--say", action="append", metavar="WRITTEN=SPOKEN",
                           help="read WRITTEN as SPOKEN, e.g. a homophone for a word the model mispronounces")
            x.add_argument("--voice-backend", type=Path, default=VOICE)
            x.add_argument("--voice-python", default=os.getenv("LVS_VOICE_PYTHON", os.getenv("LIP_VOICE_PYTHON", sys.executable)))
            x.add_argument("--asr-backend", type=Path, default=ASR)
            x.add_argument("--asr-python", default=os.getenv("LVS_ASR_PYTHON"))
        if mode != "clone":
            x.add_argument("--face", "--video", dest="video", required=True, type=Path,
                           help="source footage: one continuous shot, face visible throughout")
            x.add_argument("--start", type=float, default=0.0, help="start time in the source, seconds")
            x.add_argument("--loop-video", action="store_true", help="loop a source shorter than the speech")
            x.add_argument("--no-crop", action="store_true", help="never crop and enlarge small faces")
            x.add_argument("--accept-qc", action="store_true", help="export even if QC fails (after you looked)")
            x.add_argument("--lip-backend", type=Path, default=LIP)
            x.add_argument("--lip-python", default=os.getenv("LVS_LIP_PYTHON", sys.executable))
            x.add_argument("--face-tool", type=Path, default=FACE_TOOL)
            x.add_argument("--face-python", default=os.getenv("LVS_FACE_PYTHON", sys.executable))
            x.add_argument("--landmarker", default=os.getenv("LVS_LANDMARKER"),
                           help="face_landmarker.task (downloaded and checksummed if omitted)")
        if mode == "sync":
            x.add_argument("--audio", required=True, type=Path)
    return p


def main(argv=None):
    os.umask(0o077)
    a = parser().parse_args(argv)
    tools = {k: bool(shutil.which(k)) for k in ("ffmpeg", "ffprobe")}
    if a.mode == "doctor":
        report = {"tools": tools, "files": {p.name: p.is_file() for p in (VOICE, ASR, LIP, FACE_TOOL)}}
        if a.models:
            report["models"] = model_doctor(a.models)
        print(json.dumps(report))
        return 0 if all(tools.values()) and all(report["files"].values()) and all(
            m["ready"] for m in report.get("models", {}).values()) else 1
    work = None
    try:
        if not all(tools.values()):
            raise StudioError("ffmpeg and ffprobe are required")
        if not 1 <= a.timeout <= 7200 or not (math.isfinite(a.max_seconds) and 0.1 <= a.max_seconds <= 600):
            raise StudioError("timeout must be 1–7200 seconds and max-seconds 0.1–600")
        out = output_check(a.output, ".wav" if a.mode == "clone" else ".mp4")
        if a.mode != "clone":  # validate the video before paying for speech
            local(a.video)
            local(a.lip_backend)
            media(a.video, "video")
            if a.start < 0:
                raise StudioError("--start must be >= 0")
        if a.mode != "sync" and not (1 <= a.takes <= 8 and 1 <= a.rounds <= 8 and 0 < a.min_similarity <= 1):
            raise StudioError("takes and rounds must be 1–8, min-similarity 0–1")
        work = (a.work or out.with_name(out.name + ".work")).absolute()
        work.mkdir(parents=True, exist_ok=True)
        st = Stage(work)
        summary = {"mode": a.mode}
        if a.mode == "sync":
            speech = work / "speech.wav"
            src = local(a.audio)
            if media(src, "audio") > a.max_seconds:
                raise StudioError("audio exceeds max-seconds; split the shot")
            capture_speech(src, speech)
            speech_key = sha(speech)
        else:
            speech, speech_key, report = do_voice(a, st)
            summary["voice"] = report
        result = speech
        if a.mode != "clone":
            result, info = do_sync(a, speech, speech_key, st)
            summary.update(info)
        summary["seconds"] = round(media(result, "audio"), 3)
        publish(result, out)
        summary["output"] = str(out)
        if not a.keep_work:
            shutil.rmtree(work, ignore_errors=True)
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    except QCFailed as exc:
        say(f"error: {exc}")
        return EXIT_QC
    except (StudioError, voice_stage.VoiceError, OSError, ValueError) as exc:
        say(f"error: {exc}")
        if work:
            say(f"finished steps are kept in {work}; run the same command again to continue")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
