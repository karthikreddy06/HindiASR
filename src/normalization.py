"""Deterministic Hindi (Devanagari) Unicode normalization utilities.

Design rules:
- Apply Unicode NFC canonicalization consistently.
- Remove only explicitly listed invisible formatting/control characters.
- Standardize Devanagari danda variants (`|` -> `।`, `||` -> `॥`) and whitespace.
- Preserve all meaningful Devanagari letters, vowel matras, halant/virama,
  nukta (combining U+093C), anusvara (U+0902), chandrabindu (U+0901), and
  visarga (U+0903).
- Never transliterate Hindi into Latin script and never drop Hindi words.
- Never depend on model outputs.
"""

from __future__ import annotations

import re
import unicodedata

# Explicitly enumerated invisible formatting-only characters to strip.
INVISIBLE_CHARS: tuple[str, ...] = (
    "\u00ad",  # Soft hyphen
    "\u200b",  # Zero-width space (ZWSP)
    "\u200c",  # Zero-width non-joiner (ZWNJ)
    "\u200d",  # Zero-width joiner (ZWJ)
    "\u200e",  # Left-to-right mark
    "\u200f",  # Right-to-left mark
    "\u2060",  # Word joiner
    "\ufeff",  # Byte order mark / ZWNBSP
)
_INVISIBLE_TRANS = str.maketrans("", "", "".join(INVISIBLE_CHARS))

# Devanagari digits (U+0966..U+096F) -> ASCII digits (0..9).
_DEVANAGARI_DIGIT_TRANS = str.maketrans("०१२३४५६७८९", "0123456789")

# Punctuation stripped ONLY in evaluation normalization (kept in training/raw tiers).
EVAL_PUNCTUATION: str = (
    "।॥.,?!:;\"'“”‘’()[]{}-—–…/\\"
)
_EVAL_PUNCT_TRANS = str.maketrans(EVAL_PUNCTUATION, " " * len(EVAL_PUNCTUATION))

_WHITESPACE_RE = re.compile(r"\s+", flags=re.UNICODE)


def _collapse_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _lowercase_ascii_only(text: str) -> str:
    """Lowercase only ASCII A-Z characters, leaving Devanagari untouched."""
    return "".join(ch.lower() if "A" <= ch <= "Z" else ch for ch in text)


def normalize_for_training(text: str | None) -> str:
    """Lossless canonical normalization suitable for training targets.

    Applies Unicode NFC, removes invisible formatting characters, normalizes
    ASCII pipe dandas (`||` -> `॥`, `|` -> `।`), and collapses whitespace.
    Preserves punctuation, digits, casing, and all Devanagari marks.
    """
    if not text:
        return ""
    out = unicodedata.normalize("NFC", str(text))
    out = out.translate(_INVISIBLE_TRANS)
    out = out.replace("||", "॥").replace("|", "।")
    out = _collapse_whitespace(out)
    # Re-apply NFC after replacements for guaranteed canonical ordering.
    return unicodedata.normalize("NFC", out)


def normalize_for_eval(text: str | None) -> str:
    """Primary deterministic normalization for Hindi WER/CER evaluation.

    Builds on `normalize_for_training`, then:
    1. Converts Devanagari digits (`०–९`) to ASCII digits (`0–9`).
    2. Replaces listed punctuation marks with spaces (preventing word fusion).
    3. Lowercases ASCII Latin characters only (for mixed Hindi-English text).
    4. Collapses whitespace and trims.

    Strictly preserves Devanagari consonants, independent vowels, matras,
    halant (`्`), nukta (`़`), anusvara (`ं`), chandrabindu (`ँ`), and
    visarga (`ः`).
    """
    out = normalize_for_training(text)
    if not out:
        return ""
    out = out.translate(_DEVANAGARI_DIGIT_TRANS)
    out = out.translate(_EVAL_PUNCT_TRANS)
    out = _lowercase_ascii_only(out)
    return _collapse_whitespace(out)


def canonicalize_for_overlap(text: str | None) -> str:
    """Normalized form used strictly for cross-split transcript overlap checks."""
    return normalize_for_eval(text)
