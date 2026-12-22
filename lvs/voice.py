"""Voice stage: read the script segment by segment, several takes each, transcribe
every take, keep the best take that says exactly the script, retake only the
segments that failed, then lengthen pauses at punctuation and join.

Everything is cached under the work directory, so an interrupted run resumes
where it stopped and a finished segment is never generated again."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import audio, text as T


# Bump when scoring changes: cached scores are then recomputed from the cached takes
# (the audio is reused, only transcription and scoring run again).
CHECK_VERSION = 2


class VoiceError(Exception):
    pass


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def _save(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _state(path: Path) -> dict:
    st = _load(path, {})
    return st if st.get("v") == CHECK_VERSION else {"v": CHECK_VERSION, "takes": {}}


def score(seg_text: str, need: list, heard: dict, wav16: Path, *, min_sim: float, stray_max: float) -> dict:
    """Score one take from its transcript; pure apart from reading ``wav16``."""
    cjk = T.is_cjk(seg_text)
    toks, spans = T.heard_tokens(heard.get("words") or [], cjk)
    if not toks:  # backend without word timing: compare the plain text, no pause fixing
        toks, spans = T.tokens(heard.get("text", ""), cjk), []
    diffs, pairs, sim = T.compare(T.tokens(seg_text), toks, heard.get("pinyin"))
    bad = T.failing(diffs)
    rate, samples = audio.read(wav16)
    bounds = T.boundary_times(need, pairs, spans) if spans else []
    add, stray = audio.place_pauses(samples, rate, bounds)
    worst = max((s["seconds"] for s in stray), default=0.0)
    return {
        "ok": not bad and sim >= min_sim and worst <= stray_max,
        "sim": sim, "heard": heard.get("text", ""),
        "errors": [{k: d[k] for k in ("kind", "a", "b")} for d in bad],
        "warnings": [{k: d[k] for k in ("kind", "a", "b")} for d in diffs if d not in bad],
        "add": add, "stray": stray, "worst_stray": worst,
    }


def rank(s: dict) -> tuple:
    return (round(1 - s["sim"], 3), len(s["warnings"]), s["worst_stray"], len(s["add"]))


def make(*, ref: Path, ref_text: str, script: str, work: Path, out: Path,
         voice_python: str, voice_backend: Path, asr_python: str, asr_backend: Path,
         call, ff, seed: int = 13, takes: int = 3, rounds: int = 3, min_sim: float = 0.95,
         stray_max: float = 0.8, max_chars: int = 64, replace: dict | None = None,
         sentence_gap: float = 0.5, paragraph_gap: float = 0.8, timeout: int = 900,
         log=print) -> dict:
    """Build ``out`` (48 kHz mono WAV). ``call(argv, label, timeout)`` runs a
    subprocess and raises on failure; ``ff(*args)`` runs FFmpeg."""
    segs = T.segments(script, max_chars)
    if not segs:
        raise VoiceError("script has no speakable text")
    lang = "zh" if T.is_cjk(script) else "en"
    base = hashlib.sha1(json.dumps([_sha(voice_backend), _sha(ref), ref_text, lang, replace or {}],
                                   ensure_ascii=False).encode()).hexdigest()[:10]
    work.mkdir(parents=True, exist_ok=True)
    plans = []
    for i, seg in enumerate(segs):
        model_text, need = T.plan(seg["text"], replace)
        key = hashlib.sha1((base + model_text).encode()).hexdigest()[:10]
        d = work / f"seg{i:02d}-{key}"
        d.mkdir(exist_ok=True)
        plans.append({**seg, "i": i, "model_text": model_text, "need": need, "dir": d,
                      "state": _state(d / "state.json")})

    def good(p):
        return [n for n, s in p["state"]["takes"].items() if s["ok"]]

    for r in range(rounds):
        todo = [p for p in plans if not good(p)]
        if not todo:
            break
        jobs = []
        for p in todo:
            for k in range(takes):
                name = f"r{r}k{k}"
                if name in p["state"]["takes"]:
                    continue
                raw = p["dir"] / f"{name}.raw.wav"
                jobs.append({"p": p, "name": name, "raw": raw, "seed": seed + r * takes + k})
        gen = [j for j in jobs if not j["raw"].is_file()]
        if gen:
            log(f"voice round {r + 1}: generating {len(gen)} takes for {len(todo)} segment(s)")
            task = work / f"voice-task-r{r}.json"
            _save(task, {"ref": str(ref), "ref_text": ref_text,
                         "jobs": [{"text": j["p"]["model_text"], "seed": j["seed"], "out": str(j["raw"])} for j in gen]})
            call([voice_python, voice_backend, task], "voice backend", timeout)
        for j in jobs:
            if not j["raw"].is_file():
                raise VoiceError(f"voice backend did not write take {j['name']} of segment {j['p']['i'] + 1}")
            j["cut"], j["w16"] = j["raw"].with_suffix(".48k.wav"), j["raw"].with_suffix(".16k.wav")
            trim = "silenceremove=start_periods=1:start_threshold=-45dB"
            if not j["cut"].is_file():
                ff("-y", "-i", j["raw"], "-af", f"{trim},areverse,{trim},areverse,loudnorm=I=-16:TP=-1.5:LRA=11",
                   "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", j["cut"])
            if not j["w16"].is_file():
                ff("-y", "-i", j["cut"], "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", j["w16"])
        if not jobs:
            continue
        asr_task, asr_out = work / f"asr-task-r{r}.json", work / f"asr-out-r{r}.json"
        _save(asr_task, {"lang": lang, "out": str(asr_out),
                         "items": [{"wav": str(j["w16"]), "text": j["p"]["text"]} for j in jobs]})
        asr_out.unlink(missing_ok=True)
        call([asr_python, asr_backend, asr_task], "transcriber", timeout)
        heard = _load(asr_out, None)
        if not isinstance(heard, list) or len(heard) != len(jobs):
            raise VoiceError("transcriber returned the wrong number of results")
        for j, h in zip(jobs, heard):
            p = j["p"]
            p["state"]["takes"][j["name"]] = score(p["text"], p["need"], h, j["w16"],
                                                    min_sim=min_sim, stray_max=stray_max)
            _save(p["dir"] / "state.json", p["state"])
        for p in todo:
            n = len(good(p))
            log(f"  segment {p['i'] + 1}/{len(plans)}: {n} of {len(p['state']['takes'])} takes read the script correctly")

    rate, parts, gaps, report = 48000, [], [], []
    for p in plans:
        takes_ = p["state"]["takes"]
        ok = good(p)
        if not ok:
            best = min(takes_.values(), key=rank) if takes_ else None
            detail = "" if not best else (f"; best take similarity {best['sim']}, errors {best['errors']}, "
                                          f"heard: {best['heard'][:120]}")
            raise VoiceError(f"segment {p['i'] + 1} failed after {rounds} rounds: «{p['text'][:60]}»{detail}. "
                             "Reword it, write a homophone with --say, or add rounds; finished segments are kept")
        name = min(ok, key=lambda n: rank(takes_[n]))
        s = takes_[name]
        r_, samples = audio.read(p["dir"] / f"{name}.raw.48k.wav")
        if r_ != rate:
            raise VoiceError("unexpected sample rate in a cut take")
        parts.append(audio.insert_silence(samples, rate, [tuple(a) for a in s["add"]]))
        if p is not plans[0]:
            gaps.append(paragraph_gap if p["para"] else sentence_gap)
        report.append({"segment": p["i"] + 1, "text": p["text"], "take": name, "similarity": s["sim"],
                       "pauses_added": len(s["add"]), "warnings": s["warnings"], "takes_tried": len(takes_)})
    audio.write(out, rate, audio.join(parts, gaps, rate))
    return {"segments": report, "language": lang}
