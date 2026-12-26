# Phase 4 Report — Final Held-Out Test Evaluation (Implementation)

**Project:** HindiASR (MySivi AI Technical Hiring Assignment)
**Date:** December 26, 2026
**Status:** Kaggle Phase 4 GPU execution **COMPLETE** (Dec 26, 2026) — verified, JiWER-matched, paired-bootstrap-validated held-out test results recorded below.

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

## 3. Actual Measured Held-Out Test Results (Dec 26, 2026)

Evaluated strictly once on the pinned `google/fleurs` (`hi_in`) held-out `test` split with frozen Epoch 3 LoRA adapter (`sha256` prefix **`5a75ef383ddc2122`**), pure `torch.float16`, identical greedy decoding:

### Full Official Test Set (`N = 418`: 417 short-form + 1 long-form)

| Metric | Zero-Shot Baseline | LoRA Epoch 3 | Δ (pp) | Rel. Reduction | Paired Bootstrap 95% CI (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Normalized WER (Primary)** | 66.4246% | **47.9857%** | **-18.4389** | **-27.76%** | **`[14.64, 22.87]`** |
| **Normalized CER (Primary)** | 33.7854% | **27.1353%** | **-6.6501** | **-19.68%** | **`[3.42, 10.23]`** |
| Raw WER (Secondary) | 71.2837% | 52.3898% | -18.8939 | -26.51% | — |
| Raw CER (Secondary) | 34.7811% | 28.2966% | -6.4845 | -18.64% | — |

### Subset Breakdown & Verification

| Subset | Baseline Norm WER | Fine-Tuned Norm WER | JiWER `all_match` |
| :--- | :---: | :---: | :---: |
| Short-form (`N = 417`, ≤30 s) | 66.0653% | **47.8498%** (-18.22 pp, -27.57% rel.) | `True` (both models) |
| Long-form (`N = 1`, >30 s, 30 s chunks) | 118.31% | **67.61%** (-50.70 pp, -42.85% rel.) | Included in `N = 418` (`True`) |

- **Inference wall time:** Baseline **`146.7741 s`** | Fine-tuned **`200.292 s`** *(unmerged LoRA adapter adds runtime overhead; merging via `merge_and_unload()` eliminates this in deployment).*
- **Test diagnostic shifts (Baseline → Epoch 3):** Repetition loops **`32 → 2`** (-93.8%) | Near-truncation **`57 → 30`** (-47.4%) | **Latin script presence `7 → 241`**.
- **Archive:** `/kaggle/working/HindiASR_phase4_final_artifacts.zip`.

### Key Limitation — Unwanted Latin Script Artifacts (`7 → 241`)

- Validation-only Latin script investigation (`phase4_latin_investigation_val.json`) found unwanted Latin/Romance tokens such as **`absolvi`**, **`prend`**, and **`absolute`** inserted into Devanagari hypotheses (rising from `2 → 134` on val and `7 → 241` on test).
- **Interpretation:** Despite substantial overall WER/CER reductions (**-27.76%** / **-19.68%**) and near-elimination of repetition loops (**32 → 2**), greedy LoRA adaptation on ~6.66 h of FLEURS Hindi introduced spurious multilingual subword leakage. No post-hoc filtering or checkpoint change was applied after inspecting test results (preserving experimental integrity).
- **Future mitigation (outside this locked run):** Train with larger Hindi corpora (e.g., Kathbath/IndicVoices), inspect token-level loss/regularization or lower LR, evaluate beam search/repetition controls on validation only, and merge LoRA weights before latency benchmarking.

## 4. Next Phase

- **Phase 5:** Real-world Hindi audio demonstration completed (`4` clips, `20.757 s`, provisional refs; 3 improved, 1 mixed clip collapsed to `"absolve."`) — see [PHASE_5_REPORT.md](PHASE_5_REPORT.md) and [PHASE_5_DEMO_SCRIPT.md](PHASE_5_DEMO_SCRIPT.md).
