"""Focused unit tests for Phase 2 baseline evaluation and Parquet URL loading."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.baseline_eval import (
    BaselineConfig,
    assert_validation_only,
    run_batched_inference,
    save_baseline_artifacts,
    summarize_timing,
)
from src.preprocessing import build_fleurs_parquet_data_files


class _FakeCudaOOM(RuntimeError):
    pass


class TestBaselineEval(unittest.TestCase):
    def test_build_fleurs_parquet_data_files(self) -> None:
        fake_files = [
            "README.md",
            "hi_in/train/0000.parquet",
            "hi_in/validation/0000.parquet",
            "hi_in/test/0000.parquet",
            "en_us/train/0000.parquet",
        ]
        rev = "deadbeef"
        data_files = build_fleurs_parquet_data_files(
            dataset_id="google/fleurs",
            dataset_config="hi_in",
            dataset_revision=rev,
            list_files_fn=lambda _id, _rev: fake_files,
        )
        self.assertEqual(
            data_files["train"],
            [f"hf://datasets/google/fleurs@{rev}/hi_in/train/0000.parquet"],
        )
        self.assertEqual(
            data_files["validation"],
            [f"hf://datasets/google/fleurs@{rev}/hi_in/validation/0000.parquet"],
        )
        self.assertEqual(
            data_files["test"],
            [f"hf://datasets/google/fleurs@{rev}/hi_in/test/0000.parquet"],
        )

        with self.assertRaises(FileNotFoundError):
            build_fleurs_parquet_data_files(
                dataset_id="google/fleurs",
                dataset_config="hi_in",
                dataset_revision=rev,
                list_files_fn=lambda _id, _rev: ["hi_in/train/0000.parquet"],
            )

    def test_assert_validation_only(self) -> None:
        assert_validation_only("validation")
        with self.assertRaises(ValueError):
            assert_validation_only("test")
        with self.assertRaises(ValueError):
            assert_validation_only("train")

    def test_run_batched_inference_oom_backoff_preserves_all_samples(self) -> None:
        items = [f"x{i}" for i in range(10)]
        cleanups = {"count": 0}

        def _fake_transcribe(chunk):
            if len(chunk) > 3:
                raise _FakeCudaOOM("CUDA out of memory. Tried to allocate ...")
            return [f"pred_{x}" for x in chunk]

        preds, batch_sizes = run_batched_inference(
            items,
            _fake_transcribe,
            initial_batch_size=8,
            min_batch_size=1,
            on_oom_cleanup=lambda: cleanups.__setitem__("count", cleanups["count"] + 1),
        )
        self.assertEqual(preds, [f"pred_x{i}" for i in range(10)])
        self.assertEqual(sum(batch_sizes), 10)
        self.assertEqual(cleanups["count"], 2)  # 8 -> 4 -> 2

    def test_run_batched_inference_raises_non_oom_or_min_batch(self) -> None:
        with self.assertRaises(ValueError):
            run_batched_inference(
                ["a", "b"],
                lambda _c: (_ for _ in ()).throw(ValueError("bad input")),
                initial_batch_size=2,
            )

        with self.assertRaises(RuntimeError):
            run_batched_inference(
                ["a"],
                lambda _c: (_ for _ in ()).throw(_FakeCudaOOM("CUDA out of memory")),
                initial_batch_size=1,
                min_batch_size=1,
            )

    def test_summarize_timing(self) -> None:
        info = summarize_timing(total_audio_s=2556.0, wall_time_s=127.8, peak_vram_gib=2.5)
        self.assertAlmostEqual(info["real_time_factor"], 0.05, places=4)
        self.assertAlmostEqual(info["total_audio_hours"], 0.71, places=4)
        self.assertEqual(info["peak_vram_gib"], 2.5)

    def test_save_baseline_artifacts_and_count_guard(self) -> None:
        records = [
            {"id": 1, "duration_s": 3.0, "gender": 0, "raw_transcription": "नमस्ते भारत।"},
            {"id": 2, "duration_s": 4.0, "gender": 1, "raw_transcription": "वर्ष २०२६ में।"},
        ]
        preds = ["नमस्ते भारत", "वर्ष 2026 में"]
        cfg = BaselineConfig(expected_samples=2)
        with tempfile.TemporaryDirectory() as tmp:
            payload = save_baseline_artifacts(
                records=records,
                predictions=preds,
                config=cfg,
                output_dir=tmp,
                timing=summarize_timing(7.0, 1.4, 1.2),
                runtime_info={"device_actual": "cuda:0"},
                cross_check_jiwer=False,
            )
            self.assertEqual(payload["num_samples"], 2)
            self.assertEqual(payload["metrics"]["normalized_wer"]["error_rate_pct"], 0.0)
            self.assertGreater(payload["metrics"]["raw_wer"]["error_rate_pct"], 0.0)

            preds_lines = (Path(tmp) / "baseline_val_predictions.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(preds_lines), 2)
            saved_json = json.loads((Path(tmp) / "baseline_val_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_json["num_samples"], 2)

            with self.assertRaises(ValueError):
                save_baseline_artifacts(
                    records=records,
                    predictions=preds[:1],
                    config=cfg,
                    output_dir=tmp,
                    timing={},
                    runtime_info={},
                    cross_check_jiwer=False,
                )


if __name__ == "__main__":
    unittest.main()
