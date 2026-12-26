# Phase 2 Report — Zero-Shot Baseline Evaluation Implementation

**Project:** HindiASR (MySivi AI Technical Hiring Assignment)
**Date:** December 25, 2026
**Status:** Kaggle GPU execution **COMPLETE** (Dec 25, 2026) — real zero-shot baseline metrics recorded below.

---

## 1. Synchronized Kaggle Phase 1 Fix

- Updated [src/preprocessing.py](../src/preprocessing.py) (`build_fleurs_parquet_data_files`, `load_fleurs_parquet_dataset`, `DEFAULT_EXPECTED_SPLIT_COUNTS`) and [notebooks/HindiASR_Finetuning.ipynb](../notebooks/HindiASR_Finetuning.ipynb) (`load-dataset` cell) to use:
  1. `HfApi().list_repo_files()` on pinned revision `d5f215a493cfee7cb1c6cf53fca907904cd02f61`.
  2. Filtering `hi_in/{train,validation,test}/*.parquet` into revision-pinned `hf://datasets/...` URLs.
  3. `load_dataset("parquet", data_files=data_files)` with exact row-count assertions (`2120` / `239` / `418`).
  4. `Audio(decode=False)` and explicit SoundFile decoding.

## 2. Actual Phase 1 Kaggle Runtime Baseline (Recorded)

- **Stack:** Python `3.13.16`, PyTorch `2.11.0+cu130`, Transformers `4.57.6`, Datasets `3.6.0`, PEFT `0.18.1`, Accelerate `1.15.0`, HF Hub `0.36.2`.
- **Hardware:** `2 × Tesla T4` (`14.56 GiB` VRAM each), `31.35 GiB` RAM, `19.50 GiB` initial free disk.
- **Data:** `train` 2,120 (**6.66 h**, 5 >30 s), `validation` 239 (**0.71 h**, 0 >30 s), `test` 418 (**1.34 h**, 1 >30 s) — total **2,777 samples (~8.71 h)**, all **16 kHz**.
- **Audit:** 0 within-split dupes, 0 cross-split dupes, 0 exact/normalized cross-split text overlaps; `speaker_id` absent (limitation logged); Mel `(1, 80, 3000)` `float32`; 7/7 checks passed + 1 informational note.
- **Note:** Measured total duration (~8.71 h; 6.66 h train) is nearly 2× Phase 0 estimates (~4.6 h), so LoRA training time in Phase 3 should be scaled accordingly once baseline RTF is measured.

## 3. Phase 2 Zero-Shot Baseline Implementation

Implemented in [src/baseline_eval.py](../src/baseline_eval.py) and integrated into [notebooks/HindiASR_Finetuning.ipynb](../notebooks/HindiASR_Finetuning.ipynb):

- **Model:** `openai/whisper-small` pinned to `973afd24965f72e36ca33b3055d56a652f456b4d`.
- **Split Guard:** `assert_validation_only("validation")` strictly blocks test-split inference during Phase 2; evaluates all **239 validation samples**.
- **Device & Precision:** Explicit single GPU (`cuda:0`), `torch.float16`, verified actual device/dtype via `next(model.parameters())`, `torch.inference_mode()`.
- **Locked Decoding Config (reused identically for fine-tuned comparison):** `language="hi"`, `task="transcribe"`, `num_beams=1`, `do_sample=False`, `max_new_tokens=225`, `forced_decoder_ids=None`.
- **OOM Resilience:** `run_batched_inference` halves batch size (`8 → 4 → 2 → 1`) with `torch.cuda.empty_cache()` on CUDA OOM — never drops a sample and asserts 1-to-1 prediction count (`239`).
- **Metrics & Artifacts:** Corpus-level normalized (primary) and raw (secondary) WER/CER, `jiwer` cross-check, wall time, RTF, peak VRAM, and batch sizes used — written to `baseline_val_predictions.jsonl` and `baseline_val_metrics.json`.

## 4. Final Test Set Protocol (Proposed, Not Yet Executed)

Documented in [docs/EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md#33-proposed-final-test-evaluation-protocol-to-be-finalized-before-test-inference):
- Evaluate both baseline and final checkpoint on **all 418 official test samples** (with identical long-form decoding locked for the 1 recording >30 s).
- Additionally report the **417-sample short-form (≤30 s)** subset comparison.
- Finalize long-form decoding parameters before running test inference; never use test results for model selection.

## 5. Actual Measured Kaggle Baseline Results (Validation Split Only)

Executed Dec 25, 2026 on pinned `openai/whisper-small` (`973afd24965f72e36ca33b3055d56a652f456b4d`), **239 / 239 validation samples**, zero test inference:

| Metric | Measured Value |
| :--- | :--- |
| **Normalized WER (Primary)** | **66.8084%** |
| **Normalized CER (Primary)** | **33.3346%** |
| Raw WER (Secondary) | 71.4711% |
| Raw CER (Secondary) | 34.3690% |
| JiWER Cross-Check | `all_match = True` |
| Total Audio Duration | 2,565.12 s (0.7125 h) |
| Inference Wall Time | 84.3691 s |
| Real-Time Factor (RTF) | **0.032891** |
| Peak Allocated VRAM | **0.9888 GiB** |
| Hardware / Precision | Tesla T4 (`cuda:0`), `torch.float16`, batch size `8` (final batch `7`), 0 OOM, 0 dropped |
| Output Path | `/kaggle/working/phase2_baseline` |

- **Non-blocking warning noted:** `torch_dtype` is deprecated in newer Transformers releases; Phase 3 uses `dtype=` with fallback to `torch_dtype=` where needed.
- **Note on WER vs. Whisper paper (43.6%):** Our zero-shot validation WER (66.81%) is materially higher than the Whisper paper's FLEURS `hi` test figure; Phase 3A performs a validation-only diagnostic (empty outputs, repetition, truncation, Urdu/Latin script drift, length mismatches) before fine-tuning.

## 6. Verification & Next Step

- Local CPU unit tests: **30 / 30 passed** (`py -3.12 -m unittest discover -s tests -v`).
- **Next:** Phase 3 LoRA fine-tuning (see [PHASE_3_REPORT.md](PHASE_3_REPORT.md)).
