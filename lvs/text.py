"""Script handling: segmenting, spoken form of numbers, punctuation pauses and
transcript comparison. Standard library only, so it is unit-tested in CI.

Chinese scripts are compared by pinyin (homophones count as correct, since the
check is about what was *said*); English words are compared case-insensitively.
"""
from __future__ import annotations

import difflib
import re

DIGITS = "零一二三四五六七八九"
# Measure words after which a bare "2" is read 两, not 二.
LIANG = "个颗袋盘条道只张本人位名次遍种家所年天周题堆份块元千万亿倍杯支件句段层排行组班岁斤米页"
NUM_CHARS = set("零一二三四五六七八九十百千万亿点两分之")
PARTICLES = set("儿啊的呢吧呀嘛了哦呃嗯")
BAD_KINDS = ("wrong", "missing", "extra")
SENTENCE_END = "。！？!?…"
# Minimum pause after each punctuation mark, seconds. Enumeration comma 、 gets none.
PAUSES = {**dict.fromkeys(SENTENCE_END, 0.5), **dict.fromkeys("，,：:；;", 0.25),
          **dict.fromkeys(".", 0.5)}
HZ = r"[\u4e00-\u9fff]"
WORD = r"[A-Za-z0-9]+(?:['’][A-Za-z]+)*"
PAUSE_MARK = re.compile(r"<#([\d.]+)#>")
_MARK_BASE = 0xE000


def number(n: int) -> str:
    """Integer to Mandarin reading: 2026 -> 二千零二十六 (年 years are handled separately)."""
    n = int(n)
    if n < 10:
        return DIGITS[n]
    if n < 20:
        return "十" + (DIGITS[n % 10] if n % 10 else "")
    for unit, name in ((10**8, "亿"), (10**4, "万"), (1000, "千"), (100, "百"), (10, "十")):
        if n >= unit:
            q, r = divmod(n, unit)
            if not r:
                return number(q) + name
            zero = "零" if r < unit // 10 else ""
            one = "一" if 10 <= r < 20 else ""
            return number(q) + name + zero + one + number(r)
    raise AssertionError(n)


def _marks(s: str) -> str:
    """Replace explicit pause marks <#0.8#> with one private-use character each
    (the duration is encoded in the code point), so digits inside are not read."""
    return PAUSE_MARK.sub(lambda m: chr(_MARK_BASE + min(500, round(float(m[1]) * 100))), s)


def _is_mark(c: str) -> bool:
    return _MARK_BASE <= ord(c) <= _MARK_BASE + 500


def spoken(s: str, replace: dict | None = None, cjk: bool | None = None) -> str:
    """Text as it should be read: Arabic numerals to Chinese, %, 年, 2+measure word.
    ``replace`` maps written forms to a reading the voice model gets right."""
    s = _marks(s)
    if not (re.search(HZ, s) if cjk is None else cjk):
        return s.strip()  # English or other non-Chinese text: leave numbers to the model
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    s = re.sub(r"(\d+(?:\.\d+)?)%", r"百分之\1", s)
    s = re.sub(r"(\d{4})(?=年)", lambda m: "".join(DIGITS[int(c)] for c in m[1]), s)
    s = re.sub(r"(\d+)\.(\d+)", lambda m: number(m[1]) + "点" + "".join(DIGITS[int(c)] for c in m[2]), s)
    s = re.sub(r"(?<![\d第点十百千万亿A-Za-z])2(?=[" + LIANG + r"])", "两", s)
    s = re.sub(r"\d+", lambda m: number(m[0]), s)
    for a, b in (("÷", "除以"), ("×", "乘"), ("＝", "等于"), ("=", "等于"), ("+", "加")):
        s = s.replace(a, b)
    for a, b in (replace or {}).items():
        s = s.replace(a, b)
    return s.strip()


def tokens(s: str, cjk: bool | None = None) -> list[str]:
    """Units compared against the transcript: each Han character is one token; each
    Latin word one lower-case token. Numbers are first converted to their reading."""
    out = []
    for t in re.findall(HZ + "|" + WORD, spoken(s, cjk=cjk)):
        out.append(t if re.fullmatch(HZ, t) else t.lower().replace("’", "'"))
    return out


def is_cjk(s: str) -> bool:
    return bool(re.search(HZ, s))


def plan(s: str, replace: dict | None = None) -> tuple[str, list[list]]:
    """One segment -> (text sent to the voice model, [[tokens before, min pause s]]).
    Explicit <#x#> marks override punctuation; a mark gets a comma so the model breaths."""
    out, need, n = "", {}, 0
    for m in re.finditer(HZ + "|" + WORD + "|.", spoken(s, replace), re.S):
        c = m[0]
        if len(c) == 1 and _is_mark(c):
            if not n:
                continue
            if n not in need and not re.search(r"[，。！？：；、,.!?:;]\s*$", out):
                out += "，" if is_cjk(s) else ","
            need[n] = (ord(c) - _MARK_BASE) / 100
            continue
        out += c
        if re.fullmatch(HZ + "|" + WORD, c):
            n += 1
        elif c in PAUSES:
            need[n] = max(need.get(n, 0), PAUSES[c])
    return out.strip(), [[k, v] for k, v in sorted(need.items()) if 0 < k < n]


def _sentences(para: str) -> list[str]:
    return re.findall(r"[^。！？!?.…]+(?:[。！？!?…]+|\.(?!\d)|$)[”\"’」)]?|[。！？!?…]+", para)


def segments(text: str, max_chars: int = 64) -> list[dict]:
    """Script -> voice segments. Paragraphs never share a segment; inside a paragraph
    whole sentences are packed up to ``max_chars``; a single over-long sentence is cut
    at commas. Each segment is generated, checked and retaken on its own.
    Returns [{"text", "para"}] where ``para`` marks the first segment of a paragraph."""
    out = []
    for p, para in enumerate(x.strip() for x in re.split(r"\n\s*\n", text.replace("\r", "")) if x.strip()):
        para = " ".join(line.strip() for line in para.splitlines()) if not is_cjk(para) else \
            "".join(line.strip() for line in para.splitlines())
        cur, first = "", True
        for sent in _sentences(para):
            parts = [sent] if len(sent) <= max_chars else re.findall(r"[^，,；;、]+[，,；;、]?", sent)
            for piece in parts:
                if cur and len(cur) + len(piece) > max_chars:
                    out.append({"text": cur.strip(), "para": first})
                    cur, first = "", False
                cur += piece
        if cur.strip():
            out.append({"text": cur.strip(), "para": first})
    return [s for s in out if re.search(r"\w", s["text"])]


def _merge_numbers(words: list[dict]) -> list[dict]:
    """Whisper often splits one number over several words ("20" "26" "年", "35" "%").
    Join a word ending in a digit with a following word that starts with a digit, %, or
    a decimal point, so the number is read and compared whole."""
    out = []
    for w in words:
        text = str(w.get("w", ""))
        if out and re.search(r"\d$", out[-1]["w"].strip()) and re.match(r"\s*(\d|%|\.\d)", text):
            prev = out[-1]
            out[-1] = {**prev, "w": prev["w"].rstrip() + text.strip(), "e": w.get("e", prev.get("e"))}
        else:
            out.append({**w, "w": text})
    return out


def heard_tokens(words: list[dict], cjk: bool = True) -> tuple[list[str], list[tuple[float, float] | None]]:
    """ASR words [{w, s, e}] -> (tokens, time span per token). A word's span is split
    evenly across its tokens. A 4-digit number followed by 年 is read digit by digit."""
    words = _merge_numbers(words)
    toks, spans = [], []
    for i, w in enumerate(words):
        text = str(w.get("w", "")).strip()
        nxt = str(words[i + 1].get("w", "")).lstrip() if i + 1 < len(words) else ""
        if re.fullmatch(r"\d{4}", text) and nxt.startswith("年"):
            t = [DIGITS[int(c)] for c in text]
        else:
            t = tokens(text, cjk=cjk)
        s, e = w.get("s"), w.get("e")
        for k, tok in enumerate(t):
            toks.append(tok)
            if s is None or e is None:
                spans.append(None)
            else:
                spans.append((s + (e - s) * k / len(t), s + (e - s) * (k + 1) / len(t)))
    return toks, spans


def compare(script: list[str], heard: list[str], pinyin: dict | None = None) -> tuple[list[dict], list[tuple[int, int]], float]:
    """Compare script tokens with heard tokens.

    Returns (differences, aligned pairs [(script i, heard j)], similarity 0..1).
    Each difference is {kind, i1, i2, j1, j2, a, b} where kind is one of
    wrong / missing / extra (these fail a take) or particle / number (warnings).
    Han characters compare by ``pinyin`` (char -> toneless pinyin) when given.
    A run of number characters is compared as a whole: same length but different
    reading is ``wrong`` (增长3% read as 8%); a different length is only a warning,
    because transcripts often write numbers differently."""
    key = (lambda t: pinyin.get(t, t)) if pinyin else (lambda t: t)
    pa, pb = [key(t) for t in script], [key(t) for t in heard]
    m = difflib.SequenceMatcher(None, pa, pb, autojunk=False)
    diffs, nums, pairs, bmap = [], [], [], {}
    for tag, i1, i2, j1, j2 in m.get_opcodes():
        bmap.setdefault(i1, j1)
        if tag == "equal":
            pairs += [(i1 + k, j1 + k) for k in range(i2 - i1)]
            for k in range(i2 - i1 + 1):
                bmap.setdefault(i1 + k, j1 + k)
            continue
        for k in range(i1 + 1, i2 + 1):
            bmap.setdefault(k, j2)
        a, b = script[i1:i2], heard[j1:j2]
        x = dict(i1=i1, i2=i2, j1=j1, j2=j2, a="".join(a), b="".join(b))
        if a + b and all(c in NUM_CHARS for c in a + b):
            nums.append({**x, "kind": "number"})
            continue
        if not a:
            x["kind"] = "particle" if all(c in PARTICLES for c in b) else "extra"
        elif not b:
            x["kind"] = "missing"
        else:
            x["kind"] = "wrong"
        diffs.append(x)
    hit = {j for _, j in pairs}
    seen, r = set(), 0
    same = lambda s: s.replace("两", "二")
    while r < len(script):
        if script[r] not in NUM_CHARS:
            r += 1
            continue
        r2 = r
        while r2 < len(script) and script[r2] in NUM_CHARS:
            r2 += 1
        j1, j2 = bmap.get(r, len(heard)), bmap.get(r2, len(heard))
        while j1 > 0 and heard[j1 - 1] in NUM_CHARS and j1 - 1 not in hit:
            j1 -= 1
        while j2 < len(heard) and heard[j2] in NUM_CHARS and j2 not in hit:
            j2 += 1
        a, b = "".join(script[r:r2]), "".join(heard[j1:j2])
        seen.update(range(j1, j2))
        overlaps = any(d["i1"] < r2 and d["i2"] > r for d in diffs)
        if same(a) != same(b) and all(c in NUM_CHARS for c in b) and not overlaps:
            diffs.append(dict(kind="wrong" if len(a) == len(b) else "number",
                              i1=r, i2=r2, j1=j1, j2=j2, a=a, b=b))
        r = r2
    diffs += [x for x in nums if not x["a"] and not set(range(x["j1"], x["j2"])) & seen]
    return sorted(diffs, key=lambda d: (d["i1"], d["j1"])), pairs, round(m.ratio(), 4)


def failing(diffs: list[dict]) -> list[dict]:
    return [d for d in diffs if d["kind"] in BAD_KINDS]


def boundary_times(need: list[list], pairs: list[tuple[int, int]], spans: list) -> list[dict]:
    """For each planned pause (after ``n`` script tokens) find where in the take it
    falls: end of token n-1 and start of token n, via the alignment. Missing when
    either neighbour was not aligned."""
    to_heard = dict(pairs)
    out = []
    for n, seconds in need:
        a, b = to_heard.get(n - 1), to_heard.get(n)
        if a is None or b is None or spans[a] is None or spans[b] is None:
            out.append({"after": n, "need": seconds, "end": None, "start": None})
        else:
            out.append({"after": n, "need": seconds, "end": spans[a][1], "start": spans[b][0]})
    return out
