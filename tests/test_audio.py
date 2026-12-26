"""Unit tests for audio preprocessing, validation, and canonical waveform hashing."""

from __future__ import annotations

import math
import unittest

from src.audio import (
    canonical_waveform_sha256,
    chunk_waveform,
    quantile_summary,
    to_mono,
    validate_waveform,
)


def _sine_wave(freq_hz: float = 440.0, sr: int = 16000, duration_s: float = 1.0) -> list[float]:
    n = int(sr * duration_s)
    return [0.25 * math.sin(2.0 * math.pi * freq_hz * t / sr) for t in range(n)]


class TestAudioUtilities(unittest.TestCase):
    def test_to_mono_1d_and_2d(self) -> None:
        self.assertEqual(to_mono([0.1, -0.2, 0.3]), [0.1, -0.2, 0.3])
        stereo_last = [[0.2, 0.6], [-0.4, 0.0], [1.0, 1.0]]
        self.assertEqual(to_mono(stereo_last, channels_first=False), [0.4, -0.2, 1.0])
        stereo_first = [[0.2, -0.4, 1.0], [0.6, 0.0, 1.0]]
        self.assertEqual(to_mono(stereo_first, channels_first=True), [0.4, -0.2, 1.0])

    def test_validate_waveform_valid(self) -> None:
        wav = _sine_wave(duration_s=1.0, sr=16000)
        res = validate_waveform(wav, sample_rate=16000)
        self.assertTrue(res.is_valid)
        self.assertEqual(res.reasons, ())
        self.assertAlmostEqual(res.duration_s, 1.0, places=4)
        self.assertGreater(res.peak_abs, 0.2)
        self.assertGreater(res.rms, 0.1)

    def test_validate_waveform_failure_modes(self) -> None:
        self.assertIn("empty_audio", validate_waveform([], 16000).reasons)
        self.assertIn("silent_or_zero_audio", validate_waveform([0.0] * 16000, 16000).reasons)
        self.assertIn(
            "non_finite_samples",
            validate_waveform([0.1, float("nan")] + [0.1] * 15998, 16000).reasons,
        )
        self.assertIn(
            "non_finite_samples",
            validate_waveform([0.1, float("inf")] + [0.1] * 15998, 16000).reasons,
        )
        self.assertIn(
            "unexpected_sample_rate:8000",
            validate_waveform(_sine_wave(sr=8000, duration_s=1.0), 8000, expected_sr=16000).reasons,
        )
        self.assertTrue(
            any(
                r.startswith("too_short:")
                for r in validate_waveform(_sine_wave(duration_s=0.1), 16000).reasons
            )
        )
        self.assertTrue(
            any(
                r.startswith("too_long:")
                for r in validate_waveform([0.1] * (16000 * 31), 16000, max_duration_s=30.0).reasons
            )
        )

    def test_canonical_waveform_sha256(self) -> None:
        w1 = [0.0, 0.25, -0.5, 0.1]
        w2 = [-0.0, 0.25, -0.5, 0.1]
        w3 = [0.0, 0.26, -0.5, 0.1]
        self.assertEqual(
            canonical_waveform_sha256(w1, 16000),
            canonical_waveform_sha256(w2, 16000),
        )
        self.assertNotEqual(
            canonical_waveform_sha256(w1, 16000),
            canonical_waveform_sha256(w3, 16000),
        )
        self.assertNotEqual(
            canonical_waveform_sha256(w1, 16000),
            canonical_waveform_sha256(w1, 8000),
        )

    def test_quantile_summary(self) -> None:
        self.assertEqual(quantile_summary([])["mean"], 0.0)
        summary = quantile_summary([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(summary["min"], 1.0)
        self.assertEqual(summary["p50"], 3.0)
        self.assertEqual(summary["mean"], 3.0)
        self.assertEqual(summary["max"], 5.0)

    def test_chunk_waveform(self) -> None:
        self.assertEqual(chunk_waveform([], sample_rate=16000, chunk_duration_s=30.0), [])
        wav = list(range(100))
        chunks = chunk_waveform(wav, sample_rate=10, chunk_duration_s=4.0)
        self.assertEqual([len(c) for c in chunks], [40, 40, 20])
        self.assertEqual(chunks[0] + chunks[1] + chunks[2], wav)


if __name__ == "__main__":
    unittest.main()
