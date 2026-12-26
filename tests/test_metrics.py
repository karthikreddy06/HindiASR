"""Unit tests for WER, CER, edit counts, and error reduction helpers."""

from __future__ import annotations

import unittest

from src.metrics import (
    compute_cer_counts,
    compute_error_reduction,
    compute_wer_counts,
    evaluate_predictions,
    paired_bootstrap_ci,
)


class TestMetrics(unittest.TestCase):
    def test_perfect_match(self) -> None:
        refs = ["नमस्ते भारत", "यह हिंदी वाक्य है"]
        wer = compute_wer_counts(refs, refs)
        cer = compute_cer_counts(refs, refs)
        self.assertEqual(wer.error_rate_pct, 0.0)
        self.assertEqual(cer.error_rate_pct, 0.0)
        self.assertEqual(wer.hits, 6)

    def test_substitution_deletion_insertion(self) -> None:
        refs = ["मैं घर जाता हूँ"]
        hyps = ["मैं स्कूल जाता हूँ अब"]  # 1 sub (घर->स्कूल), 1 ins (अब)
        wer = compute_wer_counts(refs, hyps)
        self.assertEqual(wer.substitutions, 1)
        self.assertEqual(wer.deletions, 0)
        self.assertEqual(wer.insertions, 1)
        self.assertEqual(wer.ref_len, 4)
        self.assertAlmostEqual(wer.error_rate_pct, 50.0, places=4)

        cer_only_matra = compute_cer_counts(["दिन"], ["दीन"])  # 1 matra sub out of 3 code points
        self.assertEqual(cer_only_matra.substitutions, 1)
        self.assertEqual(cer_only_matra.ref_len, 3)
        self.assertAlmostEqual(cer_only_matra.error_rate_pct, 100.0 / 3.0, places=3)

    def test_mismatched_lengths_raise(self) -> None:
        with self.assertRaises(ValueError):
            compute_wer_counts(["अ"], ["अ", "आ"])
        with self.assertRaises(ValueError):
            compute_cer_counts(["अ"], [])

    def test_raw_vs_normalized_evaluation(self) -> None:
        refs = ["वर्ष २०२६ में।"]
        hyps = ["वर्ष 2026 में|"]
        res = evaluate_predictions(refs, hyps)
        # Normalized collapses digits and strips dandas -> 0% error
        self.assertEqual(res["normalized_wer"]["error_rate_pct"], 0.0)
        self.assertEqual(res["normalized_cer"]["error_rate_pct"], 0.0)
        # Raw penalizes २०२६ vs 2026 and में। vs में|
        self.assertGreater(res["raw_wer"]["error_rate_pct"], 0.0)
        self.assertGreater(res["raw_cer"]["error_rate_pct"], 0.0)

    def test_error_reduction(self) -> None:
        red = compute_error_reduction(baseline_err=40.0, finetuned_err=25.0)
        self.assertAlmostEqual(red["absolute_reduction_pp"], 15.0, places=4)
        self.assertAlmostEqual(red["relative_reduction_pct"], 37.5, places=4)

    def test_paired_bootstrap_ci_deterministic(self) -> None:
        refs = ["मैं घर जाता हूँ", "यह हिंदी वाक्य है", "आज मौसम अच्छा है", "भारत एक महान देश है"]
        base = ["मैं स्कूल जाता हूँ अब", "यह गलत वाक्य है", "आज मौसम खराब है", "भारत एक देश है"]
        ft = ["मैं घर जाता हूँ", "यह हिंदी वाक्य है", "आज मौसम अच्छा है", "भारत एक महान देश है"]
        ci1 = paired_bootstrap_ci(refs, base, ft, char_level=False, n_bootstrap=300, seed=42)
        ci2 = paired_bootstrap_ci(refs, base, ft, char_level=False, n_bootstrap=300, seed=42)
        self.assertEqual(ci1, ci2)
        self.assertGreater(ci1["observed_diff_pp"], 0.0)
        self.assertLessEqual(ci1["ci95_low_pp"], ci1["observed_diff_pp"])
        self.assertGreaterEqual(ci1["ci95_high_pp"], ci1["observed_diff_pp"])
        with self.assertRaises(ValueError):
            paired_bootstrap_ci(refs, base[:2], ft)


if __name__ == "__main__":
    unittest.main()
