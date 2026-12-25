"""Unit tests for deterministic Hindi Devanagari Unicode normalization."""

from __future__ import annotations

import unittest

from src.normalization import (
    canonicalize_for_overlap,
    normalize_for_eval,
    normalize_for_training,
)


class TestHindiNormalization(unittest.TestCase):
    def test_empty_and_none(self) -> None:
        self.assertEqual(normalize_for_training(None), "")
        self.assertEqual(normalize_for_training(""), "")
        self.assertEqual(normalize_for_training("   \t\n  "), "")
        self.assertEqual(normalize_for_eval(None), "")
        self.assertEqual(normalize_for_eval(""), "")
        self.assertEqual(normalize_for_eval("  \u200b\u200d\ufeff  "), "")

    def test_nfc_canonicalizes_nukta_variants_and_preserves_nukta(self) -> None:
        # U+0958 (precomposed QA) and U+0915 + U+093C (KA + NUKTA) must match after NFC
        precomposed = "\u0958दम"
        decomposed = "\u0915\u093cदम"
        self.assertEqual(normalize_for_training(precomposed), normalize_for_training(decomposed))
        self.assertEqual(normalize_for_eval(precomposed), normalize_for_eval(decomposed))
        # Meaningful nukta contrast MUST be preserved (राज vs राज़)
        self.assertNotEqual(normalize_for_eval("राज"), normalize_for_eval("राज़"))
        self.assertIn("\u093c", normalize_for_eval("राज़"))

    def test_preserves_matras_halant_anusvara_chandrabindu_visarga(self) -> None:
        # Contains matras (ि ी ु ू े ै ो ौ), halant (्), anusvara (ं), chandrabindu (ँ), visarga (ः)
        text = "प्रातः माँ हिंदी विद्यार्थी को सूर्य की रोशनी में पढ़ना चाहिए"
        self.assertEqual(normalize_for_training(text), text)
        self.assertEqual(normalize_for_eval(text), text)
        for mark in ("\u094d", "\u0902", "\u0901", "\u0903", "\u093f", "\u0940", "\u094b"):
            self.assertIn(mark, normalize_for_eval(text))
        # Chandrabindu vs anusvara distinction must remain intact
        self.assertNotEqual(normalize_for_eval("हँस"), normalize_for_eval("हंस"))

    def test_strips_invisible_formatting_characters(self) -> None:
        dirty = "\ufeffनमस्ते\u200b \u200cभारत\u200d\u2060 \u00adदेश\u200e\u200f"
        self.assertEqual(normalize_for_training(dirty), "नमस्ते भारत देश")
        self.assertEqual(normalize_for_eval(dirty), "नमस्ते भारत देश")

    def test_danda_and_punctuation_handling(self) -> None:
        text = "यह पहला वाक्य है| और यह दूसरा|| क्या आप ठीक हैं?"
        # Training tier preserves punctuation while normalizing ASCII pipe dandas
        self.assertEqual(
            normalize_for_training(text),
            "यह पहला वाक्य है। और यह दूसरा॥ क्या आप ठीक हैं?",
        )
        # Eval tier strips listed punctuation without fusing neighboring words
        self.assertEqual(
            normalize_for_eval(text),
            "यह पहला वाक्य है और यह दूसरा क्या आप ठीक हैं",
        )
        self.assertEqual(normalize_for_eval("भारत-नेपाल,सीमा"), "भारत नेपाल सीमा")

    def test_digit_normalization(self) -> None:
        text = "वर्ष २०२६ में १५ लोग आए।"
        self.assertEqual(normalize_for_training(text), text)
        self.assertEqual(normalize_for_eval(text), "वर्ष 2026 में 15 लोग आए")

    def test_mixed_hindi_english_no_transliteration(self) -> None:
        text = "MySivi AI का Speech Recognition बहुत Useful है!"
        self.assertEqual(
            normalize_for_eval(text),
            "mysivi ai का speech recognition बहुत useful है",
        )
        # Hindi script stays Devanagari (not transliterated)
        self.assertIn("बहुत", normalize_for_eval(text))

    def test_idempotency_and_overlap_helper(self) -> None:
        raw = "  \ufeff“नमस्ते,” भारत २०२६|| "
        once = normalize_for_eval(raw)
        twice = normalize_for_eval(once)
        self.assertEqual(once, twice)
        self.assertEqual(canonicalize_for_overlap(raw), once)


if __name__ == "__main__":
    unittest.main()
