# Phase 4 Report — Final Held-Out Test Evaluation (Implementation)

**Project:** HindiASR (MySivi AI Technical Hiring Assignment)
**Date:** December 26, 2026
**Status:** Standalone Kaggle Phase 4 script implemented & locally tested — **awaiting Kaggle GPU execution** (no test metrics fabricated).

---

## 1. Frozen Checkpoint & Locked Protocol

- **Base Model:** `openai/whisper-small` (`973afd24965f72e36ca33b3055d56a652f456b4d`), pure `torch.float16`, `cuda:0`.
- **Frozen Adapter:** Epoch 3 (`best_adapter`), SHA-256 prefix **`5a75ef383ddc2122`** (asserted before inference; `r=32`, `lora_alpha=64`, `q_proj`/`v_proj`).
- **Locked Decoding (identical for baseline & fine-tuned):** `language="hi"`, `task="transcribe"`, `num_beams=1`, `do_sample=False`, `max_new_tokens=225`, `forced_decoder_ids=None`, `torch.inference_mode()`.
- **Dataset:** Pinned `google/fleurs` (`hi_in`) **`test` split only** (`d5f215a493cfee7cb1c6cf53fca907904cd02f61`, `418` rows).
- **Long-Form Handling (the 1 recording >30.0 s):** Deterministic **non-overlapping 30.0 s chunked decoding** (`[0:30s], [30:60s], ...`), each chunk decoded with the identical greedy Whisper settings and joined with a single space. Used identically for both zero-shot baseline and Epoch 3 LoRA.
- **Dual Reporting:**
  1. **Primary Official Test Set (`N = 418`):** all official test recordings (417 short-form + 1 long-form).
  2. **Secondary Short-Form Subset (`N = 417`):** ≤30.0 s recordings only (pure single-window comparison).
- **Uncertainty:** Paired bootstrap **95% confidence intervals** (`n_bootstrap=2000`, `seed=42`) on Δ = `baseline - finetuned` (pp) for normalized/raw WER & CER.
- **Independent Verification:** Corpus-level `jiwer` cross-check (`all_match`) on both 418- and 417-sample sets.
- **Validation-Only Latin Script Investigation:** Analyzes exact ASCII Latin tokens/characters in `/kaggle/working/phase3_finetuning/finetuned_val_predictions.jsonl` vs. `baseline_val_predictions.jsonl` and validation references (`phase4_latin_investigation_val.json`). Test split receives **counts-only** diagnostics (no manual tuning or model changes).

## 2. Exported Artifacts (`/kaggle/working/phase4_final_test/`)

- `test_predictions_baseline.jsonl` (418 rows)
- `test_predictions_finetuned.jsonl` (418 rows)
- `phase4_test_summary.json` (418 & 417 metrics, JiWER checks, bootstrap CIs, timing/RTF/VRAM, long-form metadata, test diagnostic counts)
- `phase4_latin_investigation_val.json` (validation-only Latin token/char breakdown)
- `phase4_final_comparison.png` (418/417 comparison bars + paired bootstrap 95% CI plot)
- `/kaggle/working/HindiASR_phase4_final_artifacts.zip` (with SHA-256)

## 3. Verification Status

- Local unit tests (`paired_bootstrap_ci` + full suite): executed below.
- Kaggle Phase 4 GPU execution: **pending** (do not report test WER/CER until executed).
