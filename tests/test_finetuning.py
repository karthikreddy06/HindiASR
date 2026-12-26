"""Focused CPU unit tests for Phase 3 LoRA fine-tuning helpers."""

from __future__ import annotations

import unittest

from src.finetuning import (
    TrainingConfig,
    analyze_prediction_diagnostics,
    build_lora_config_dict,
    build_resume_state_check,
    compute_accum_windows,
    is_better_checkpoint,
    pad_and_mask_labels,
    select_smoke_batch_size,
    should_step_scheduler,
    validate_label_lengths,
    validate_smoke_test_result,
)


class TestFinetuningHelpers(unittest.TestCase):
    def test_analyze_prediction_diagnostics(self) -> None:
        rows = [
            {
                "id": 1,
                "reference_raw": "नमस्ते भारत देश",
                "prediction_raw": "नमस्ते भारत देश",
                "reference_normalized": "नमस्ते भारत देश",
                "prediction_normalized": "नमस्ते भारत देश",
            },
            {
                "id": 2,
                "reference_raw": "यह वाक्य है",
                "prediction_raw": "",
                "reference_normalized": "यह वाक्य है",
                "prediction_normalized": "",
            },
            {
                "id": 3,
                "reference_raw": "एक दो तीन चार",
                "prediction_raw": "एक दो एक दो एक दो एक दो एक दो एक दो",
                "reference_normalized": "एक दो तीन चार",
                "prediction_normalized": "एक दो एक दो एक दो एक दो एक दो एक दो",
            },
            {
                "id": 4,
                "reference_raw": "नमस्ते भारत",
                "prediction_raw": "نمستے بھارت",
                "reference_normalized": "नमस्ते भारत",
                "prediction_normalized": "نمستے بھارت",
            },
        ]
        diag = analyze_prediction_diagnostics(rows)
        self.assertEqual(diag["num_samples"], 4)
        self.assertEqual(diag["empty_count"], 1)
        self.assertEqual(diag["repetition_count"], 1)
        self.assertEqual(diag["arabic_urdu_script_present_count"], 1)
        self.assertEqual(diag["non_devanagari_dominant_count"], 1)
        self.assertEqual(diag["length_ratio_gt_2_0"], 1)
        self.assertEqual(diag["length_ratio_lt_0_5"], 1)

    def test_pad_and_mask_labels_bos_strip(self) -> None:
        seqs = [
            [50258, 50276, 50359, 10, 20, 50257],
            [50258, 50276, 50359, 30, 50257],
        ]
        out = pad_and_mask_labels(seqs, pad_token_id=50257, bos_token_id=50258)
        self.assertEqual(out[0], [50276, 50359, 10, 20, 50257])
        self.assertEqual(out[1], [50276, 50359, 30, 50257, -100])

    def test_lora_config_has_no_seq2seq_task_type(self) -> None:
        kwargs = build_lora_config_dict(TrainingConfig())
        self.assertNotIn("task_type", kwargs)
        self.assertEqual(kwargs["r"], 32)
        self.assertEqual(kwargs["lora_alpha"], 64)
        self.assertEqual(kwargs["lora_dropout"], 0.05)
        self.assertEqual(kwargs["target_modules"], ["q_proj", "v_proj"])

    def test_is_better_checkpoint_tie_breaking(self) -> None:
        self.assertTrue(is_better_checkpoint(40.0, 25.0, 1.0, 45.0, 20.0, 0.9))
        self.assertFalse(is_better_checkpoint(45.0, 20.0, 0.9, 44.0, 25.0, 1.0))
        self.assertTrue(is_better_checkpoint(40.0, 20.0, 1.0, 40.0, 21.0, 0.9))
        self.assertTrue(is_better_checkpoint(40.0, 20.0, 0.8, 40.0, 20.0, 0.9))
        self.assertFalse(is_better_checkpoint(40.0, 20.0, 0.9, 40.0, 20.0, 0.9))

    def test_validate_smoke_test_result(self) -> None:
        ok = validate_smoke_test_result(1.25, [0.0, 0.05, 0.12])
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["nonzero_grad_tensors"], 2)
        with self.assertRaises(RuntimeError):
            validate_smoke_test_result(float("nan"), [0.1])
        with self.assertRaises(RuntimeError):
            validate_smoke_test_result(1.2, [0.0, 0.0])
        with self.assertRaises(RuntimeError):
            validate_smoke_test_result(1.2, [0.1, float("inf")])

    def test_validate_label_lengths(self) -> None:
        ok = validate_label_lengths([[50258, 10, 20, 50257], [50258, 30, 50257]], bos_token_id=50258, max_len=4, split_name="val")
        self.assertEqual(ok["max"], 3)
        self.assertEqual(ok["overflow_count"], 0)
        with self.assertRaises(ValueError):
            validate_label_lengths([[50258, 1, 2, 3, 4, 50257]], bos_token_id=50258, max_len=4, split_name="train")

    def test_compute_accum_windows_final_incomplete(self) -> None:
        wins = compute_accum_windows(num_batches=5, accum_steps=2)
        self.assertEqual(wins, [(0, 2, 2), (2, 4, 2), (4, 5, 1)])
        # Ensure sum of exact weights per full+partial window averages correctly
        self.assertEqual(sum(w[2] for w in wins), 5)

    def test_should_step_scheduler_gradscaler_overflow(self) -> None:
        self.assertTrue(should_step_scheduler(65536.0, 65536.0))
        self.assertTrue(should_step_scheduler(65536.0, 131072.0))
        self.assertFalse(should_step_scheduler(65536.0, 32768.0))

    def test_select_smoke_batch_size_oom_backoff(self) -> None:
        cleanups = {"n": 0}

        def _try(bs):
            if bs > 4:
                raise RuntimeError("CUDA out of memory")
            return {"bs": bs, "loss": 1.5}

        bs, acc, res = select_smoke_batch_size(
            initial_bs=8,
            effective_bs=16,
            try_fn=_try,
            min_bs=1,
            on_oom_cleanup=lambda: cleanups.__setitem__("n", cleanups["n"] + 1),
        )
        self.assertEqual((bs, acc, res["bs"], cleanups["n"]), (4, 4, 4, 1))

    def test_build_resume_state_check(self) -> None:
        good = {
            "epoch": 2, "global_step": 266, "batch_size": 8, "grad_accum_steps": 2,
            "optimizer": {}, "scheduler": {}, "scaler": {}, "best_wer": 40.0,
            "best_cer": 20.0, "best_vloss": 0.9, "best_ep": 2, "no_improve": 0,
            "history": [{}, {}], "py_rng": None, "np_rng": None, "torch_rng": None,
        }
        info = build_resume_state_check(good)
        self.assertEqual((info["batch_size"], info["grad_accum_steps"], info["history_len"]), (8, 2, 2))
        bad = dict(good); bad.pop("batch_size")
        with self.assertRaises(KeyError):
            build_resume_state_check(bad)


if __name__ == "__main__":
    unittest.main()
