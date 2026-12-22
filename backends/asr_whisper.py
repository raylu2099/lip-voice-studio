#!/usr/bin/env python3
"""Local Whisper transcriber used to check every voice take against the script.

Task JSON: {"lang": "zh"|"en", "out": "/abs/result.json", "items": [{"wav", "text"}]}
Result JSON (same order): [{"text", "words": [{"w", "s", "e"}], "pinyin": {char: pinyin}}]

Engines: Apple Silicon uses mlx-audio's Whisper port; elsewhere faster-whisper
(CTranslate2). Both run Whisper large-v3-turbo (MIT licence) on this machine;
no audio leaves it. The script text is used only for the pinyin table, never
as a decoding prompt, so the check cannot be biased toward the expected words.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import sys

MLX_MODEL = "mlx-community/whisper-large-v3-turbo"
MLX_REVISION = "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb"
CT2_MODEL = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
# The MLX conversion ships weights only; tokenizer, feature extractor and the
# alignment heads used for word timing come from OpenAI's original repository.
OPENAI_MODEL = "openai/whisper-large-v3-turbo"
OPENAI_REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
PROMPT = {"zh": "以下是普通话的句子。", "en": None}


def engine() -> str:
    choice = os.environ.get("LVS_ASR_ENGINE", "auto")
    if choice != "auto":
        return choice
    return "mlx" if sys.platform == "darwin" and platform.machine() == "arm64" else "faster-whisper"


def transcribe_mlx(items, lang):
    from mlx_audio.stt.utils import load_model
    model = load_model(os.environ.get("LVS_ASR_MODEL", MLX_MODEL),
                       revision=None if os.environ.get("LVS_ASR_MODEL") else MLX_REVISION)
    if getattr(model, "_processor", None) is None:
        from huggingface_hub import snapshot_download
        from transformers import WhisperProcessor
        extra = Path(snapshot_download(OPENAI_MODEL, revision=OPENAI_REVISION, allow_patterns=["*.json", "*.txt"]))
        model._processor = WhisperProcessor.from_pretrained(str(extra))
        heads = json.loads((extra / "generation_config.json").read_text()).get("alignment_heads")
        if heads:
            model.set_alignment_heads(heads)
    for it in items:
        r = model.generate(it["wav"], language=lang, word_timestamps=True, temperature=0.0,
                           condition_on_previous_text=False, initial_prompt=PROMPT[lang])
        words = [{"w": w["word"], "s": float(w["start"]), "e": float(w["end"])}
                 for seg in (r.segments or []) for w in seg.get("words", [])]
        yield {"text": r.text.strip(), "words": words}


def transcribe_ct2(items, lang):
    from faster_whisper import WhisperModel
    device = os.environ.get("LVS_ASR_DEVICE", "auto")
    model = WhisperModel(os.environ.get("LVS_ASR_MODEL", CT2_MODEL), device=device,
                         compute_type=os.environ.get("LVS_ASR_COMPUTE", "default"))
    for it in items:
        segs, _ = model.transcribe(it["wav"], language=lang, word_timestamps=True, beam_size=5,
                                   temperature=0.0, condition_on_previous_text=False,
                                   initial_prompt=PROMPT[lang])
        segs = list(segs)
        words = [{"w": w.word, "s": float(w.start), "e": float(w.end)} for s in segs for w in (s.words or [])]
        yield {"text": "".join(s.text for s in segs).strip(), "words": words}


def pinyin_table(texts):
    from pypinyin import lazy_pinyin  # required for Chinese: homophones must not fail a take
    chars = {c for t in texts for c in t if "\u4e00" <= c <= "\u9fff"}
    return {c: lazy_pinyin(c)[0] for c in chars}


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        task = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        lang, items = task["lang"], task["items"]
        if lang not in PROMPT or not isinstance(items, list):
            raise ValueError("lang must be zh or en and items a list")
        run = transcribe_mlx if engine() == "mlx" else transcribe_ct2
        results = list(run(items, lang))
        if lang == "zh":
            # Toneless pinyin for every Han character the checker will compare. The
            # script's own number readings are added by the caller's tokenizer.
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from lvs.text import spoken
            table = pinyin_table([spoken(it["text"]) for it in items] + [r["text"] for r in results]
                                 + [spoken(w["w"], cjk=True) for r in results for w in r["words"]]
                                 + ["零一二三四五六七八九十百千万亿点两"])
            for r in results:
                r["pinyin"] = table
        out = Path(task["out"])
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
        tmp.replace(out)
        return 0
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
        print(f"transcriber: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
