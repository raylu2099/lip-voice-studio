#!/usr/bin/env python3
"""Offline paired trials. No inference, uploads or changes to studio defaults."""
import argparse
from array import array
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import statistics
import sys
import tempfile
import unicodedata
import wave

import studio

SCENES = {"front", "turn", "small", "fast_digits"}
AXES = {"lip": ("lip_sync", "face_stability", "teeth", "pauses", "complete"),
        "voice": ("similarity", "naturalness", "pauses", "complete")}
SIDES = ("A", "B")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(studio.local(path).read_text(encoding="utf-8"))


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)


def sha(path):
    h = hashlib.sha256()
    with studio.local(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def clean(text):
    # Keep signs, decimal points, percent, case, names, negations and units.
    return "".join(c for c in unicodedata.normalize("NFKC", text)
                   if not c.isspace() and c not in "，,。！？!?；;、")


def transcript(expected, heard):
    a, b = clean(expected), clean(heard)
    # Character error distance over the entire utterance.
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        curr = [i]
        for j, y in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[-1] + 1, prev[j-1] + (x != y)))
        prev = curr
    return {"edits": prev[-1], "characters": len(a), "exact": bool(a) and a == b}


def fingerprint(track, inputs, seed):
    keys = {"video", "audio"} if track == "lip" else {"reference", "reference_text", "text"}
    require(track in AXES and set(inputs) == keys, "wrong input keys")
    receipt = {k: sha(inputs[k]) for k in sorted(keys)}
    if track == "voice":
        require(type(seed) is int and 0 <= seed < 2**32, "invalid seed")
        receipt["seed"] = seed
    return receipt


def samples(path):
    with wave.open(str(path)) as f:
        require((f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 16000),
                "need 16 kHz mono PCM16")
        pcm = array("h", f.readframes(f.getnframes()))
    if sys.byteorder != "little":
        pcm.byteswap()
    require(len(pcm) >= 1600, "audio too short")
    return pcm


def quiet(pcm):
    # Consecutive 20 ms windows below -40 dBFS, including head and tail.
    spans = []
    start = None
    for i in range(0, len(pcm) + 1, 320):
        frame = pcm[i:i+320]
        if len(frame) == 320 and sum(x*x for x in frame) < 320 * 327.68**2:
            if start is None:
                start = i
        elif start is not None:
            if i - start >= 1920:
                spans.append([start // 16, i // 16])
            start = None
    return spans


def correlation(a, b):
    length = min(len(a), len(b))
    a, b = a[:length], b[:length]
    power = math.sqrt(sum(x*x for x in a) * sum(y*y for y in b))
    return sum(x*y for x, y in zip(a, b)) / power if power else 0.0


def geometry(path):
    data = json.loads(studio.call(["ffprobe", "-v", "error", "-protocol_whitelist",
        "file,pipe", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,start_time",
        "-of", "json", studio.local(path)], "ffprobe", 30))
    s = data["streams"][0]
    require(s["r_frame_rate"] == s["avg_frame_rate"] == "25/1", "need 25 fps")
    return (s["width"], s["height"]), int(s["nb_frames"]), float(s["start_time"])


def landmarks(source, output, count, offset):
    rows = json.loads(studio.call(["swift", Path(__file__).with_name("landmarks.swift"),
                                   count, offset, source, output], "Vision", 120))
    drift, aperture = [], []
    for left, right in zip(*rows, strict=True):
        if left and right:
            drift.append(math.sqrt(statistics.mean((a-b)**2 for a, b in
                                                   zip(left[:6], right[:6]))) * 100)
            aperture.append(abs(left[6] - right[6]))
    return {"sampled": count, "matched": len(drift),
            "mean_drift_pct": statistics.mean(drift) if drift else None,
            "mean_aperture_delta": statistics.mean(aperture) if aperture else None}


def render(track, case, item, folder, token, vision):
    path = studio.local(item["output"])
    require(sha(path) == item["output_sha256"], "output hash mismatch")
    inputs = case["inputs"]
    seconds = studio.media(path, "audio")
    require(.1 <= seconds <= 30, "invalid short trial duration")
    studio.ff("-xerror", "-i", path, "-map", "0:a:0", "-map", "0:v:0?", "-f", "null", "-")
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        audio = Path(tmp) / "audio.wav"
        studio.capture_speech(path, audio, 16000)
        studio.reject_silence(audio)
        pcm = samples(audio)
        metrics = {"raw_seconds": seconds, "quiet_ms": quiet(pcm)}
        if track == "voice":
            dest = folder / (token + ".wav")
            # Constant gain only. Peak limit avoids clipping on sparse audio.
            rms = math.sqrt(statistics.mean(x*x for x in pcm))
            gain = min(2603 / rms, 30000 / max(map(abs, pcm)))
            studio.ff("-i", audio, "-af", f"volume={gain}", "-map_metadata", "-1", dest)
        else:
            source, speech = map(studio.local, (inputs["video"], inputs["audio"]))
            size, base, offset = geometry(source)
            actual, frames, start = geometry(path)
            require(abs(start) < .001 and abs(offset) <= .041, "unexpected timeline offset")
            expected = samples(speech)
            length = len(expected) / 16000
            require(size == actual and abs(base/25 - length) <= .041
                    and abs(frames/25 - length) <= .11 and abs(seconds - length) <= .11,
                    "geometry or duration mismatch")
            studio.reject_exact_passthrough(source, path)
            metrics.update(raw_frames=frames, source_frames=base, source_start_s=offset,
                           audio_cosine=correlation(expected, pcm))
            require(metrics["audio_cosine"] >= .97, "audio mismatch or offset")
            if vision:
                metrics["vision"] = landmarks(source, path, min(base, frames), offset)
            dest = folder / (token + ".mp4")
            # Review the same audio bytes, strip metadata, do not pad or loop.
            studio.ff("-i", path, "-i", speech, "-map", "0:v:0", "-map", "1:a:0",
                      "-map_metadata", "-1", "-map_chapters", "-1", "-t", str(length),
                      "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p",
                      "-c:a", "aac", "-b:a", "128k", dest)
            require(abs(geometry(dest)[1]/25 - length) <= .021, "review video truncated")
            seconds = length
        metrics.update(seconds=seconds, review_file=dest.name, review_sha256=sha(dest))
    return metrics


def prepare(plan, out, vision=False):
    track, configs, cases = plan["track"], plan["configs"], plan["cases"]
    require(track in AXES and len(configs) == 2 and cases, "need two configs and cases")
    for c in configs.values():
        require(all(isinstance(c.get(k), str) and c[k].strip() for k in
                    ("weights", "settings", "machine", "clock")), "incomplete config")
    require(len({c["id"] for c in cases}) == len(cases), "duplicate case id")
    out.mkdir(mode=0o700)
    blind = out / ".incomplete"
    blind.mkdir()
    key = {"track": track, "configs": configs, "pairs": {}, "plan": plan}
    ballot = {"reviewer": "", "track": track, "pairs": {}}
    seen = set()
    seen_voice = set()
    swaps = [i % 2 for i in range(len(cases))]
    rng = secrets.SystemRandom()
    if rng.randrange(2):
        swaps = [1-i for i in swaps]
    rng.shuffle(swaps)
    for case, swap in zip(cases, swaps):
        ticket = fingerprint(track, case["inputs"], case.get("seed"))
        identity = json.dumps(ticket, sort_keys=True)
        require(identity not in seen, "duplicate input and seed")
        seen.add(identity)
        require(case["scene"] in SCENES and type(case["held_out"]) is bool, "invalid case")
        require(set(case["runs"]) == set(configs), "missing candidate, record failures explicitly")
        label = secrets.token_hex(6)
        order = list(configs)
        if swap:
            order.reverse()
        pair = key["pairs"][label] = {"id": case["id"], "sides": {}}
        if track == "voice":
            expected = studio.read_text(case["inputs"]["text"], "target")
            voice_id = (ticket["reference"], clean(expected), ticket["seed"])
            require(voice_id not in seen_voice and voice_id[1], "duplicate or empty voice prompt")
            seen_voice.add(voice_id)
            ref = blind / (label + "-ref.wav")
            studio.capture_speech(case["inputs"]["reference"], ref, 16000)
            studio.reject_silence(ref)
            pair["reference_sha256"] = sha(ref)
        else:
            expected = case.get("expected", "")
            ref = blind / (label + "-ref.mp4")
            studio.ff("-i", studio.local(case["inputs"]["video"]), "-map", "0:v:0",
                      "-map_metadata", "-1", "-map_chapters", "-1", "-an", "-c:v", "copy", ref)
            pair["reference_sha256"] = sha(ref)
        require(isinstance(expected, str), "expected must be text")
        pair["expected"] = expected
        votes = {}
        for side, name in zip(SIDES, order):
            run = case["runs"][name]
            require(run["input_sha256"] == ticket, "different input or seed")
            wall = run["wall_s"]
            require(type(wall) in (int, float) and math.isfinite(wall) and wall > 0,
                    "need positive elapsed time including failed attempts")
            record = pair["sides"][side] = {"config": name, "wall_s": wall}
            if "failure" in run:
                require(run["failure"].strip() and "output" not in run, "ambiguous failure")
                record["failure"] = run["failure"]
                continue
            record.update(render(track, case, run, blind, label + "-" + side, vision))
            heard = run.get("heard", "")
            record["asr"] = transcript(expected, heard) if expected and heard else None
            votes[side] = {**dict.fromkeys(AXES[track]), "transcript": "", "notes": ""}
        if votes:
            ballot["pairs"][label] = votes
    save(out / "key.json", key)
    ballot["trial"] = sha(out / "key.json")
    save(blind / "ballot.json", ballot)
    blind.rename(out / "blind")
    return len(ballot["pairs"])


def score(out, ballots, observations=False):
    key = read(out / "key.json")
    track = key["track"]
    axes = AXES[track]
    cases = {c["id"]: c for c in key["plan"]["cases"]}
    voters = set()
    required = {k: {s for s, row in p["sides"].items() if "failure" not in row}
                for k, p in key["pairs"].items()}
    for ballot in ballots:
        reviewer = ballot["reviewer"].strip().casefold()
        require(reviewer and reviewer not in voters, "missing or repeated reviewer")
        voters.add(reviewer)
        require(ballot["trial"] == sha(out / "key.json") and ballot["track"] == track,
                "different trial")
        require({k: set(v) for k, v in ballot["pairs"].items()} ==
                {k: v for k, v in required.items() if v}, "incomplete ballot")
    totals = {name: {"attempts": 0, "failed": 0, "wall_s": 0, "usable_s": 0,
                     "usable": 0, "passed": dict.fromkeys(axes, 0)}
              for name in key["configs"]}
    paired = set()
    reviewed = len(voters) >= 2
    have_script = all(clean(p["expected"]) for p in key["pairs"].values())
    for label, pair in key["pairs"].items():
        case = cases[pair["id"]]
        if "reference_sha256" in pair:
            suffix = "-ref.wav" if track == "voice" else "-ref.mp4"
            require(sha(out / "blind" / (label + suffix)) == pair["reference_sha256"],
                    "reference changed")
        if len(required[label]) == 2 and case["held_out"] and clean(pair["expected"]):
            paired.add(case["scene"])
        for side, row in pair["sides"].items():
            total = totals[row["config"]]
            total["attempts"] += 1
            total["wall_s"] += row["wall_s"]
            if "failure" in row:
                total["failed"] += 1
                continue
            require(sha(out / "blind" / row["review_file"]) == row["review_sha256"],
                    "review media changed")
            votes = [b["pairs"][label][side] for b in ballots]
            for v in votes:
                require(all(type(v[k]) is bool or (observations and v[k] is None) for k in axes)
                        and v["transcript"].strip(),
                        "each axis needs a boolean and a full transcript")
                if not all(v[k] for k in axes) or (row["asr"] and not row["asr"]["exact"]):
                    require(v["notes"].strip(), "document failures or ASR disagreement")
            if observations:
                # A partial observation is never a release vote, even when every
                # reviewer happened to fill every field. Keep abstentions visible.
                row["observations"] = {
                    k: {"yes": sum(v[k] is True for v in votes),
                        "no": sum(v[k] is False for v in votes),
                        "unknown": sum(v[k] is None for v in votes)}
                    for k in axes
                }
                row["full_text_matches"] = (
                    sum(transcript(pair["expected"], v["transcript"])["exact"] for v in votes)
                    if clean(pair["expected"]) else None)
            if observations or not reviewed:
                row["usable"] = None
                continue
            passed = {k: all(v[k] for v in votes) for k in axes}
            if clean(pair["expected"]):
                passed["complete"] &= all(transcript(pair["expected"], v["transcript"])["exact"]
                                          for v in votes)
            else:
                passed["complete"] = None
            row.update(consensus=passed, usable=all(passed.values()) if passed["complete"] is not None else None)
            for k in axes:
                total["passed"][k] += int(bool(passed[k]))
            if row["usable"]:
                total["usable"] += 1
                total["usable_s"] += row["seconds"]
    for t in totals.values():
        t["seconds_per_usable_minute"] = 60 * t["wall_s"] / t["usable_s"] if t["usable_s"] else None
        if observations or not reviewed or not have_script:
            t.update(usable=None, usable_s=None, seconds_per_usable_minute=None)
            t["passed"]["complete"] = None
        if observations or not reviewed:
            t["passed"] = None
    # Compare complete held-out suites only. Repeats of one sentence are not
    # independent voice prompts. A tie never breaks on elapsed time.
    covered = SCENES <= paired if track == "lip" else voice_coverage(cases, key["pairs"])
    winner = None
    if not observations and reviewed and have_script and covered and all(c["held_out"] for c in cases.values()):
        a, b = sorted(totals, key=lambda n: -totals[n]["usable"])
        if totals[a]["usable"] > totals[b]["usable"] and all(
                totals[a]["passed"][k] >= totals[b]["passed"][k] for k in axes):
            winner = a
    return {"observations_only": observations, "reviewers": len(voters), "held_out_paired_scenes": sorted(paired),
            "coverage_met": covered, "scripts_complete": have_script, "winner": winner,
            "same_timing_basis": len({(c["machine"], c["clock"])
                                      for c in key["configs"].values()}) == 1,
            "totals": totals, "pairs": key["pairs"]}


def voice_coverage(cases, pairs):
    repeats = Counter()
    for pair in pairs.values():
        c = cases[pair["id"]]
        runs = list(c["runs"].values())
        if c["held_out"] and all("failure" not in r for r in runs):
            inp = runs[0]["input_sha256"]
            repeats[inp["reference"], inp["reference_text"], clean(pair["expected"])] += 1
    return len({text for (_, _, text), n in repeats.items() if n >= 2}) >= 2


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze", help="print the receipt for one case before inference")
    freeze.add_argument("case", type=Path)
    prep = sub.add_parser("prepare", help="validate recorded attempts and create a private trial")
    prep.add_argument("plan", type=Path)
    prep.add_argument("out", type=Path)
    prep.add_argument("--vision", action="store_true", help="macOS only, run face landmarks")
    report = sub.add_parser("score", help="verify files and combine independent ballots")
    report.add_argument("--observations", action="store_true",
                        help="count partial observations without ranking or usability claims")
    report.add_argument("out", type=Path)
    report.add_argument("ballots", nargs="*", type=Path)
    a = parser.parse_args()
    try:
        if a.command == "freeze":
            case = read(a.case)
            result = fingerprint(case["track"], case["inputs"], case.get("seed"))
        elif a.command == "prepare":
            result = {"review_sets": prepare(read(a.plan), a.out, a.vision)}
        else:
            result = score(a.out, [read(p) for p in a.ballots], a.observations)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (studio.StudioError, ValueError, OSError, IndexError, TypeError, KeyError,
            AttributeError, wave.Error, EOFError) as e:
        parser.exit(1, f"error: {e}\n")


if __name__ == "__main__":
    main()
