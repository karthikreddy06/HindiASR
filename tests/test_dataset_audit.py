"""Unit tests for schema validation, duplicate detection, split integrity, and preprocessing."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from src.dataset_audit import (
    FLEURS_REQUIRED_COLUMNS,
    audit_splits,
    detect_duplicate_hashes,
    detect_speaker_overlap,
    detect_transcript_overlap,
    validate_schema,
)
from src.preprocessing import Phase1Config, process_example, write_jsonl_manifest


def _make_record(
    rid: int,
    raw_text: str,
    audio_hash: str,
    duration_s: float = 4.0,
    sr: int = 16000,
    audio_valid: bool = True,
    reasons: list[str] | None = None,
    speaker_id: str | None = None,
    token_len: int = 20,
) -> dict:
    rec = {
        "id": rid,
        "gender": 0,
        "raw_transcription": raw_text,
        "transcription": raw_text,
        "sample_rate": sr,
        "duration_s": duration_s,
        "audio_valid": audio_valid,
        "audio_sha256": audio_hash,
        "label_token_len": token_len,
        "exclusion_reasons": list(reasons or []),
    }
    if speaker_id is not None:
        rec["speaker_id"] = speaker_id
    return rec


class TestDatasetAuditAndPreprocessing(unittest.TestCase):
    def test_schema_validation(self) -> None:
        ok = validate_schema(list(FLEURS_REQUIRED_COLUMNS))
        self.assertTrue(ok["is_valid"])
        self.assertFalse(ok["has_speaker_id"])

        bad = validate_schema(["id", "audio", "transcription"])
        self.assertFalse(bad["is_valid"])
        self.assertIn("raw_transcription", bad["missing_columns"])

    def test_duplicate_detection_within_and_cross_split(self) -> None:
        splits = {
            "train": [
                _make_record(1, "क", "h1"),
                _make_record(2, "ख", "h1"),  # within-split dup
                _make_record(3, "ग", "h_leak"),
            ],
            "test": [
                _make_record(4, "घ", "h_leak"),  # cross-split dup
            ],
        }
        dups = detect_duplicate_hashes(splits)
        self.assertEqual(dups["within_split_duplicate_groups"]["train"], 1)
        self.assertEqual(dups["cross_split_duplicate_count"], 1)
        self.assertEqual(dups["cross_split_duplicates"][0]["hash"], "h_leak")

    def test_transcript_overlap_detects_normalized_match(self) -> None:
        splits = {
            "train": [_make_record(1, "नमस्ते भारत।", "h1")],
            "validation": [_make_record(2, "नमस्ते\u200b भारत|", "h2")],
            "test": [_make_record(3, "अलग वाक्य है", "h3")],
        }
        ov = detect_transcript_overlap(splits)
        self.assertEqual(ov["exact_overlap_counts"]["train_vs_validation"], 0)
        self.assertEqual(ov["normalized_overlap_counts"]["train_vs_validation"], 1)
        self.assertEqual(ov["normalized_overlap_counts"]["train_vs_test"], 0)

    def test_speaker_overlap_conditional(self) -> None:
        without_spk = {
            "train": [_make_record(1, "अ", "h1")],
            "test": [_make_record(2, "आ", "h2")],
        }
        res_none = detect_speaker_overlap(without_spk)
        self.assertFalse(res_none["available"])

        with_spk = {
            "train": [_make_record(1, "अ", "h1", speaker_id="spk_1")],
            "test": [
                _make_record(2, "आ", "h2", speaker_id="spk_1"),
                _make_record(3, "इ", "h3", speaker_id="spk_2"),
            ],
        }
        res_spk = detect_speaker_overlap(with_spk)
        self.assertTrue(res_spk["available"])
        self.assertEqual(res_spk["overlap_counts"]["train_vs_test"], 1)

    def test_audit_splits_summary_and_exclusions(self) -> None:
        splits = {
            "train": [
                _make_record(1, "एक दो", "h1", duration_s=3.0, token_len=15),
                _make_record(
                    2,
                    "",
                    "h2",
                    duration_s=35.0,
                    audio_valid=False,
                    reasons=["empty_target_transcript", "too_long:35.000s"],
                    token_len=500,
                ),
            ],
            "validation": [_make_record(3, "तीन चार", "h3", duration_s=5.0, token_len=12)],
        }
        report = audit_splits(splits, max_duration_s=30.0, max_label_tokens=448)
        tr = report["per_split"]["train"]
        self.assertEqual(tr["num_rows"], 2)
        self.assertEqual(tr["missing_raw_transcription"], 1)
        self.assertEqual(tr["too_long_count"], 1)
        self.assertEqual(tr["token_overflow_count"], 1)
        self.assertEqual(tr["invalid_audio_count"], 1)
        self.assertEqual(tr["excluded_count"], 1)
        self.assertEqual(report["total_exclusions"], 1)

    def test_process_example_and_manifest_write(self) -> None:
        wav = [0.2 * math.sin(2.0 * math.pi * 440.0 * t / 16000) for t in range(16000)]
        good_ex = {
            "id": 101,
            "gender": 1,
            "raw_transcription": "नमस्ते\u200b भारत|",
            "transcription": "नमस्ते भारत",
            "audio": {"array": wav, "sampling_rate": 16000},
        }
        rec, out_wav = process_example(good_ex, split="train", config=Phase1Config())
        self.assertTrue(rec["keep"])
        self.assertIsNotNone(out_wav)
        self.assertEqual(rec["normalized_train_text"], "नमस्ते भारत।")
        self.assertEqual(rec["normalized_eval_text"], "नमस्ते भारत")
        self.assertIsNotNone(rec["audio_sha256"])

        bad_ex = {
            "id": 102,
            "gender": 0,
            "raw_transcription": "   ",
            "transcription": "",
            "audio": {"bytes": b"not_real_audio"},
        }

        def _broken_decoder(_: bytes):
            raise RuntimeError("corrupt flac")

        bad_rec, bad_wav = process_example(
            bad_ex, split="train", decode_fn=_broken_decoder
        )
        self.assertFalse(bad_rec["keep"])
        self.assertIsNone(bad_wav)
        self.assertIn("empty_target_transcript", bad_rec["exclusion_reasons"])
        self.assertIn("audio_decode_error:RuntimeError", bad_rec["exclusion_reasons"])

        with tempfile.TemporaryDirectory() as tmp:
            out_path = write_jsonl_manifest([rec, bad_rec], Path(tmp) / "train.jsonl")
            lines = out_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)


if __name__ == "__main__":
    unittest.main()
