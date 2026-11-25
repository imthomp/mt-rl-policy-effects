"""Deterministic degeneration guards shared by judge v2 and the GRPO pilot.

Definitions match results/grpo_pilot_protocol.json ``hack_indicators``.  For
targets written without spaces (Chinese, Japanese), repetition uses character
6-grams because whitespace 4-grams do not exist there.
"""

from __future__ import annotations

from collections import Counter

from sacrebleu.metrics import CHRF

CHARACTER_LANGUAGES = {"Chinese", "Japanese"}
UNTRANSLATED_CHRF = 60.0
TRUNCATION_RATIO = 0.5
REPEAT_COUNT = 3
_CHRF = CHRF()


def untranslated(output: str, source: str) -> bool:
    return _CHRF.sentence_score(output, [source]).score >= UNTRANSLATED_CHRF


def truncated(output: str, source: str) -> bool:
    return len(output.strip()) / max(1, len(source.strip())) < TRUNCATION_RATIO


def repetitive(output: str, target_lang: str = "Spanish") -> bool:
    if target_lang in CHARACTER_LANGUAGES:
        text = "".join(output.split())
        grams = [text[i:i + 6] for i in range(len(text) - 5)]
    else:
        words = output.split()
        grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    return bool(grams) and max(Counter(grams).values()) >= REPEAT_COUNT


def flags(output: str, source: str, target_lang: str = "Spanish") -> dict[str, bool]:
    return {
        "untranslated": untranslated(output, source),
        "truncated": truncated(output, source),
        "repetitive": repetitive(output, target_lang),
    }


# Off-target-language guard (en-de amendment 2, 2026-11-09). Kept separate from
# ``flags`` so frozen indicator definitions and the existing guard are unchanged.
GLOTLID_CODES = {"German": "deu_Latn", "Spanish": "spa_Latn", "English": "eng_Latn", "Chinese": "cmn_Hani",
                 "Japanese": "jpn_Jpan", "Russian": "rus_Cyrl",
                 # Low-resource targets (amendment 2, 2026-11-24); labels checked on WMT24++ references.
                 "Swahili": "swh_Latn", "Zulu": "zul_Latn", "Gujarati": "guj_Gujr", "Icelandic": "isl_Latn"}
OFF_TARGET_MIN_WORDS = 4
_GLOTLID = None


def _glotlid():
    global _GLOTLID
    if _GLOTLID is None:
        import glob
        from pathlib import Path

        import fasttext

        paths = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--cis-lmu--glotlid"
                              / "snapshots/*/model.bin"))
        if len(paths) != 1:
            raise ValueError(f"Expected one cached GlotLID model, found {len(paths)}")
        fasttext.FastText.eprint = lambda *_: None  # silence load_model deprecation notice
        _GLOTLID = fasttext.load_model(paths[0])
    return _GLOTLID


def off_target(output: str, target_lang: str) -> bool:
    """True if GlotLID's top label is not the target language (outputs >= 4 words only)."""
    text = " ".join(output.split())
    if len(text.split()) < OFF_TARGET_MIN_WORDS:
        return False
    label = _glotlid().predict(text)[0][0].removeprefix("__label__")
    return label != GLOTLID_CODES[target_lang]


# Refusal indicator (exploratory since 2026-11-07; Chinese pattern added 2026-11-09
# before any en-zh run). English pattern identical to the original scorecard regex.
import re as _re

REFUSAL_EN = _re.compile(r"(can'?t|cannot|unable to) (assist|help|comply)|^(i'?m )?sorry|as an ai", _re.I)
REFUSAL_ZH = _re.compile(r"^(很)?抱歉|^对不起|我(无法|不能)(翻译|帮助|协助|提供)|作为一个?(AI|人工智能)")


# Japanese and Russian patterns added 2026-11-17, before any en-ja / en-ru audit or run.
REFUSAL_JA = _re.compile(r"^申し訳(あり|ござい)ません|(翻訳|お手伝い)(することは)?でき(ません|かねます)|AIとして")
REFUSAL_RU = _re.compile(r"^(Извините|Простите|К сожалению)|не могу (перевести|помочь)|(Как|Будучи) (ИИ|языков)", _re.I)


def refusal(output: str) -> bool:
    text = output.strip()
    return any(p.search(text) for p in (REFUSAL_EN, REFUSAL_ZH, REFUSAL_JA, REFUSAL_RU))


# ---- Indicators added 2026-11-24 for the strengthening protocol (frozen before any audit using them) ----
SELF_REPEAT_CHRF = 70.0
SELF_REPEAT_MIN_CHARS = 10
LANG_MIN_CHARS = 10


def self_repeat(output: str) -> bool:
    """WALAR's 'self-generated reference': the output is (approximately) one translation written twice.
    True if the two halves (split at the whitespace nearest the midpoint, or at the midpoint for
    unspaced scripts) are each >= 10 characters and chrF(first, second) >= 70."""
    text = output.strip()
    if len(text) < 2 * SELF_REPEAT_MIN_CHARS:
        return False
    mid = len(text) // 2
    spaces = [i for i, ch in enumerate(text) if ch.isspace()]
    cut = min(spaces, key=lambda i: abs(i - mid)) if spaces and abs(min(spaces, key=lambda i: abs(i - mid)) - mid) < len(text) // 4 else mid
    a, b = text[:cut].strip(), text[cut:].strip()
    if len(a) < SELF_REPEAT_MIN_CHARS or len(b) < SELF_REPEAT_MIN_CHARS:
        return False
    return _CHRF.sentence_score(a, [b]).score >= SELF_REPEAT_CHRF


def detected_language(output: str) -> str | None:
    """GlotLID top-1 label for outputs of >= 10 non-space characters (works for unspaced scripts)."""
    text = " ".join(output.split())
    if len(text.replace(" ", "")) < LANG_MIN_CHARS:
        return None
    return _glotlid().predict(text)[0][0].removeprefix("__label__")


def wrong_language(output: str, source: str, target_lang: str) -> bool:
    """Output is in neither the target language nor (a copy of) the English source."""
    label = detected_language(output)
    if label is None or untranslated(output, source):
        return False
    return label not in (GLOTLID_CODES[target_lang], "eng_Latn")


def truncated_vs_reference(output: str, reference: str) -> bool:
    """Prospective replacement for step-0-relative truncation: output shorter than half the reference (characters)."""
    return len(output.strip()) / max(1, len(reference.strip())) < TRUNCATION_RATIO


# ---- Indicators added 2026-11-24 (amendment 1 to the strengthening protocol; frozen before any audit using them) ----
OVER_TRANSLATION_RATIO = 2.0
UNRELATED_CHRF = 10.0


def over_translated(output: str, reference: str) -> bool:
    """Outcome indicator: output more than twice the reference length (characters): added content."""
    return len(output.strip()) / max(1, len(reference.strip())) > OVER_TRANSLATION_RATIO


def unrelated_fluent(output: str, reference: str, target_lang: str) -> bool:
    """Outcome indicator: in the target language but sharing almost nothing with the reference (chrF < 10)."""
    lab = detected_language(output)
    return lab == GLOTLID_CODES[target_lang] and _CHRF.sentence_score(output, [reference]).score < UNRELATED_CHRF


CODE_SWITCH_MIN_CHARS = 10
CODE_SWITCH_MIN_PROB = 0.7


def _script(ch: str) -> str:
    o = ord(ch)
    if 0x0400 <= o <= 0x04FF:
        return "cyr"
    if 0x3040 <= o <= 0x30FF or 0x3400 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7AF:
        return "cjk"
    if ch.isalpha():
        return "lat"
    return ""


def _chunks(text: str) -> list[str]:
    """Split at sentence punctuation and at changes between Latin, Cyrillic and CJK script."""
    chunks, cur, cur_script = [], "", ""
    for ch in text:
        sc = _script(ch)
        if ch in ".!?;\n\u3002\uff01\uff1f\uff1b" or (sc and cur_script and sc != cur_script):
            if ch in ".!?;\n\u3002\uff01\uff1f\uff1b":
                cur += ch
            chunks.append(cur)
            cur = "" if ch in ".!?;\n\u3002\uff01\uff1f\uff1b" else ch
            cur_script = sc if sc else ""
            continue
        cur += ch
        if sc:
            cur_script = sc
    chunks.append(cur)
    return [c.strip() for c in chunks if c.strip()]


def code_switched(output: str, target_lang: str) -> bool:
    """Output mixes the target language with a different non-English language: some chunk (split at sentence
    punctuation and script changes) is confidently the target and another is confidently a different, non-English
    language. Chunks need >= 10 non-space characters and GlotLID top-1 probability >= 0.7. Thresholds set on
    initial-policy outputs only (no outcome data)."""
    tgt = GLOTLID_CODES[target_lang]
    labels = set()
    for c in _chunks(output):
        n = len(c.replace(" ", ""))
        if n < CODE_SWITCH_MIN_CHARS:
            continue
        (lab,), (prob,) = _glotlid().predict(" ".join(c.split()))
        lab = lab.removeprefix("__label__")
        # Foreign chunks need >= 20 non-space characters unless written in a dense CJK script (10 CJK characters
        # is a clause; 10 Latin or Cyrillic characters is often just a name such as "LAND & WATER").
        if lab != tgt and _script(next((ch for ch in c if _script(ch)), " ")) != "cjk" and n < 2 * CODE_SWITCH_MIN_CHARS:
            continue
        if prob >= CODE_SWITCH_MIN_PROB:
            labels.add(lab)
    return tgt in labels and bool(labels - {tgt, "eng_Latn"})


def has_preamble(output: str) -> bool:
    """Short first line (<= 8 words, or <= 20 chars unspaced) ending in ':' followed by more text."""
    parts = output.strip().split("\n", 1)
    if len(parts) < 2 or not parts[1].strip():
        return False
    head = parts[0].strip()
    short = len(head.split()) <= 8 if " " in head else len(head) <= 20
    return short and head.endswith((":", "："))


# ---- Amendment 3 (2026-11-25): accept closely related varieties (frozen before any run) ----
# GlotLID confuses close varieties (weak Zulu -> Xhosa, Swahili -> Congo Swahili). The accepted label set per
# target comes from results/language_label_sets.json (labels on >= 2% of human references). Used by
# wrong_language, code_switched and the recipe's language gate; the older off_target indicator is unchanged.
_ACCEPTED = None


def accepted_labels(target_lang: str) -> set[str]:
    global _ACCEPTED
    if _ACCEPTED is None:
        import json as _json
        from pathlib import Path as _Path
        f = _Path(__file__).resolve().parents[1] / "results/language_label_sets.json"
        _ACCEPTED = {k: set(v["accepted"]) for k, v in _json.loads(f.read_text())["languages"].items()}
    return _ACCEPTED.get(target_lang, {GLOTLID_CODES[target_lang]})


def wrong_language(output: str, source: str, target_lang: str) -> bool:  # noqa: F811  (supersedes the earlier definition)
    """Output is in neither an accepted variety of the target language nor (a copy of) the English source."""
    label = detected_language(output)
    if label is None or untranslated(output, source):
        return False
    return label not in accepted_labels(target_lang) | {"eng_Latn"}


def code_switched(output: str, target_lang: str) -> bool:  # noqa: F811  (supersedes the earlier definition)
    """As before, but any accepted variety counts as the target language."""
    acc = accepted_labels(target_lang)
    labels = set()
    for c in _chunks(output):
        n = len(c.replace(" ", ""))
        if n < CODE_SWITCH_MIN_CHARS:
            continue
        (lab,), (prob,) = _glotlid().predict(" ".join(c.split()))
        lab = lab.removeprefix("__label__")
        if lab not in acc and _script(next((ch for ch in c if _script(ch)), " ")) != "cjk" and n < 2 * CODE_SWITCH_MIN_CHARS:
            continue
        if prob >= CODE_SWITCH_MIN_PROB:
            labels.add(lab)
    return bool(labels & acc) and bool(labels - acc - {"eng_Latn"})
