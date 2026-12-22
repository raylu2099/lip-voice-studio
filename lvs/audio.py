"""Mono PCM16 WAV helpers in pure Python: silence finding, pause padding and joining.
FFmpeg does resampling and loudness; this module only moves samples around."""
from __future__ import annotations

from array import array
import math
import sys
import wave


def read(path) -> tuple[int, array]:
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: expected mono 16-bit PCM")
        rate = w.getframerate()
        data = array("h", w.readframes(w.getnframes()))
    if sys.byteorder != "little":
        data.byteswap()
    return rate, data


def write(path, rate: int, samples: array) -> None:
    out = array("h", samples)
    if sys.byteorder != "little":
        out.byteswap()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(out.tobytes())


def energy_db(samples: array, rate: int, hop: float = 0.01) -> list[float]:
    """RMS per hop in dB relative to the loudest hop (0 dB = loudest)."""
    n = max(1, int(rate * hop))
    rms = []
    for i in range(0, len(samples), n):
        block = samples[i:i + n]
        rms.append(math.sqrt(sum(x * x for x in block) / len(block)) if block else 0.0)
    top = max(rms, default=0.0) or 1.0
    return [20 * math.log10(r / top + 1e-6) for r in rms]


def silences(samples: array, rate: int, floor_db: float = -35.0, least: float = 0.05,
             hop: float = 0.01) -> list[tuple[float, float]]:
    """Quiet stretches [(start s, end s)] at least ``least`` long. Two stretches
    separated by under 60 ms of noise count as one."""
    db = energy_db(samples, rate, hop)
    out, start = [], None
    for i, v in enumerate(db + [0.0]):
        if v < floor_db and start is None:
            start = i
        elif v >= floor_db and start is not None:
            if (i - start) * hop >= least:
                a, b = start * hop, i * hop
                if out and a - out[-1][1] <= 0.06:
                    out[-1] = (out[-1][0], b)
                else:
                    out.append((a, b))
            start = None
    return out


def place_pauses(samples: array, rate: int, boundaries: list[dict]) -> tuple[list[tuple[float, float]], list[dict]]:
    """Decide where to lengthen pauses. ``boundaries`` come from text.boundary_times.

    Only a pause the voice already made is lengthened; a comma the model read
    through is left alone (forcing silence there sounds cut off). A sentence end
    with no pause gets one at the quietest point between the two words.
    Returns ([(time s, seconds to add)], stray pauses not at punctuation)."""
    quiet = silences(samples, rate)
    db = energy_db(samples, rate)
    used, add = set(), []
    for bd in boundaries:
        if bd["end"] is None:
            continue
        mid = (bd["end"] + bd["start"]) / 2
        best = None
        for k, (a, b) in enumerate(quiet):
            if k in used:
                continue
            dist = max(a - mid, mid - b, 0)
            if dist < (0.3 if b - a >= 0.12 else 0.12) and (best is None or dist < best[0]):
                best = (dist, k)
        if best is not None:
            used.add(best[1])
            a, b = quiet[best[1]]
            if bd["need"] - (b - a) > 0.03:
                add.append(((a + b) / 2, bd["need"] - (b - a)))
        elif bd["need"] >= 0.4:
            lo, hi = int((bd["end"] - 0.05) * 100), int((bd["start"] + 0.12) * 100)
            cand = [i for i in range(max(0, lo), min(hi, len(db)))]
            if cand:
                i = min(cand, key=lambda i: db[i] + 40 * abs(i / 100 - mid))
                if db[i] < -20:
                    add.append((i / 100, bd["need"]))
    length = len(samples) / rate
    stray = [{"at": round(a, 2), "seconds": round(b - a, 2)} for k, (a, b) in enumerate(quiet)
             if k not in used and a > 0.15 and b < length - 0.15 and b - a >= 0.35]
    return sorted(add), stray


def insert_silence(samples: array, rate: int, add: list[tuple[float, float]], fade: float = 0.008) -> array:
    """Insert ``seconds`` of silence at each time, with a short fade either side."""
    out, at, f = array("h"), 0, max(1, int(rate * fade))
    for t, seconds in sorted(add) + [(len(samples) / rate, 0.0)]:
        cut = min(len(samples), int(t * rate))
        part = array("h", samples[at:cut])
        if seconds and len(part) > 2 * f:
            for k in range(f):
                part[-1 - k] = int(part[-1 - k] * k / f)
        if out and len(part) > 2 * f and at:
            for k in range(f):
                part[k] = int(part[k] * k / f)
        out += part
        out += array("h", bytes(2 * int(seconds * rate)))
        at = cut
    return out


def join(parts: list[array], gaps: list[float], rate: int) -> array:
    """Concatenate with ``gaps[i]`` seconds of silence after part i (len(gaps) == len(parts)-1)."""
    out = array("h")
    for i, p in enumerate(parts):
        out += p
        if i < len(gaps):
            out += array("h", bytes(2 * int(gaps[i] * rate)))
    return out
