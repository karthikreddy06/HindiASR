# Phase 3 Report — Hindi Whisper-Small LoRA Fine-Tuning Implementation

**Project:** HindiASR (MySivi AI Technical Hiring Assignment)
**Date:** December 26, 2026
**Status:** Phase 3D standalone recovery & pure-FP16 validation verification **COMPLETE** (Dec 26, 2026) — Epoch 3 adapter frozen (`sha256` prefix `5a75ef383ddc2122`).

---

## 1. Training Configuration (Locked)

| Parameter | Value |
| :--- | :--- |
| Base Model | `openai/whisper-small` (`973afd24965f72e36ca33b3055d56a652f456b4d`) |
| Train Split | **2,115** eligible short-form (≤30 s) samples (`train`, 5 >30 s excluded & documented) |
| Validation Split | **239 / 239** samples (all ≤30 s; 0.7125 h) |
| Test Split | **Strictly untouched** (0 test inferences in Phase 3) |
| LoRA Config | `r=32`, `lora_alpha=64`, `lora_dropout=0.05`, `target_modules=["q_proj", "v_proj"]`, `bias="none"`, `task_type=None` |
| Precision | **FP32 base & trainable LoRA weights** + `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` (safe AdamW updates, zero `"unscale FP16 gradients"` failure, Tensor Core speed) |
| Hardware | Single Tesla T4 (`cuda:0`, 14.56 GiB VRAM) |
| Batch / Grad Accum | `batch_size=8` (OOM backoff to `4/2/1`), `grad_accum_steps=2` (eff. batch 16) |
| Optimizer / Schedule | `AdamW` (`lr=1e-4`, `weight_decay=0.01`), linear warmup (`10%`), cosine decay, `max_grad_norm=1.0` |
| Epochs / Early Stop | `max_epochs=5`, `early_stopping_patience=2` |
| Selection Rule | Lowest **normalized validation WER** (tie-break: normalized val CER, then val loss) |
| Seed | `42` |
| Output Dir | `/kaggle/working/phase3_finetuning` |

## 2. Key Engineering Choices & Compatibility

1. **PEFT 0.18.1 + Transformers 4.57.6 + Whisper:** `task_type=None` wraps `WhisperForConditionalGeneration` as a plain `PeftModel`, forwarding `input_features` and `labels` cleanly without `PeftModelForSeq2SeqLM` `input_ids` assumptions. Verified dynamically during **Phase 3B** smoke test (forward/backward, finite loss, nonzero adapter gradients).
2. **BOS Handling & Loss Masking:** `pad_and_mask_labels` strips one leading BOS (`decoder_start_token_id = 50258`) from tokenized target sequences before padding with `-100`, preventing double BOS when Whisper shifts labels internally.
3. **Validation-Only Baseline Diagnostic (Phase 3A):** Inspects `baseline_val_predictions.jsonl` for empty outputs, 3-gram/adjacent-word repetition, near-truncation, Devanagari vs. Latin/Arabic-Urdu script drift, and hypothesis/reference length ratios before touching training. Releases `baseline_model` from GPU memory cleanly.
4. **Identical Validation Decoding:** Every epoch validates all 239 samples with the **exact Phase 2 settings** (`language="hi"`, `task="transcribe"`, `num_beams=1`, `do_sample=False`, `max_new_tokens=225`, `forced_decoder_ids=None`).
5. **Checkpoint Persistence & Resume:** Saves `epoch_<N>/` adapter + `training_state.pt` (model optimizer/scheduler/scaler/history/best tracking/RNG states) and updates `best_adapter/` whenever val WER improves. Set `RESUME_FROM_CHECKPOINT` to resume after Kaggle interruption.
6. **Deprecation Hygiene:** Uses `dtype=` (with fallback to `torch_dtype=` if needed) to eliminate the Phase 2 deprecation warning.

## 3. Estimated Kaggle GPU Runtime (Grounded in Phase 2 RTF)

- **Measured Phase 2 baseline validation eval (239 samples, 0.7125 h):** **84.4 s** (`RTF = 0.0329`, peak `0.99 GiB`).
- **Estimated Phase 3 runtime on 1×T4 (5 epochs max, ~133 opt steps/epoch):** **[Estimate]**
  - Phase 3A (diagnostics + cleanup): **<1 min**
  - Phase 3B (audio prep, LoRA init, smoke test): **~2–4 min**
  - Phase 3C (train forward/backward ~2–3 min/epoch + val loss + greedy val eval ~1.5 min/epoch): **~4–6 min/epoch → ~20–30 min** total (less if early stopping triggers)
  - Phase 3D (best adapter reload, sanity check, plots, JSON export): **~2–3 min**
  - **Total estimated wall time:** **~25–40 min** (estimated peak VRAM ~4–7 GiB on 14.56 GiB T4).

## 4. Actual Phase 3A Kaggle Diagnostics (Measured Dec 26, 2026)

Validation-only diagnostic over all **239** Phase 2 zero-shot predictions (`/kaggle/working/phase3_finetuning/phase3a_baseline_diagnostics.json`):

| Diagnostic Metric | Count / Value | Interpretation |
| :--- | :--- | :--- |
| Samples | 239 | Full validation split |
| Empty outputs | **0** | No silent failures |
| Repetition loops | **21 (8.8%)** | Significant driver of greedy WER |
| Near-truncation (`≥223/225` tokens) | **29 (12.1%)** | Often co-occurs with loops |
| Non-Devanagari dominant | **0** | Hindi language prompt worked cleanly |
| Latin script present | 2 | Expected loanwords/names |
| Arabic/Urdu script present | 3 | Minor Devanagari↔Urdu script drift |
| Length ratio `<0.5×` / `>1.5×` / `>2.0×` | 2 / 16 / **9** | Tail inflation from hallucinations/loops |
| Length ratio stats (min / p50 / mean / p95 / max) | `0.083` / `1.0` / `1.07` / `1.731` / **`4.733`** | Median exact match; right-tail loop inflation |
| GPU cleanup after releasing baseline | `0.0089 GiB` allocated / `0.0215 GiB` reserved | Ready for LoRA training |

*Protocol discipline:* Locked greedy decoding (`language="hi"`, `task="transcribe"`, `num_beams=1`, `do_sample=False`, `max_new_tokens=225`, `forced_decoder_ids=None`) is **NOT** silently altered (no repetition penalties added).

## 5. Pre-Training Fixes Applied (Before Phase 3B–3D)

1. **Fail-fast OOM recovery (no silent epoch retry):** Phase 3C never repeats optimizer updates without rollback. On CUDA OOM, it frees memory and raises with the exact last complete checkpoint path and recommended `batch_size`/`grad_accum_steps` to resume cleanly.
2. **GradScaler-guarded LR scheduler:** Advances `scheduler.step()` and `global_step` **only** when `scaler.get_scale() >= scale_before` (skipped overflow steps never advance LR).
3. **Exact final accumulation window scaling:** Divides loss by exact window length (`win_size = win_end - win_start`), not always `grad_accum_steps`.
4. **Phase 3B smoke-test OOM backoff + disk export:** Tests `batch_size` (`8→4→2→1`) preserving effective batch 16, asserts finite loss & nonzero finite adapter gradients, and writes `phase3b_smoke_test.json`.
5. **Decoder label-length verification:** Asserts all 2,115 train and 239 validation label sequences satisfy `<= 448` tokens after single leading BOS stripping.
6. **Verified checkpoint resume:** Persists & restores `batch_size`, `grad_accum_steps`, optimizer, scheduler, scaler, `global_step`, `best_*`, `no_improve`, `history`, and RNG states via `set_peft_model_state_dict`.
7. **Consistent evaluation precision:** Phase 3D reloads base model in **pure FP16** (`PeftModel`) matching Phase 2 baseline precision & decoding kwargs identically; Phase 3C epoch-end validation precision (`amp_fp16`) is explicitly logged.

## 6. Actual Phase 3B Smoke Test Results (Measured Dec 26, 2026)

| Metric | Measured Value |
| :--- | :--- |
| Smoke test loss | **`3.3274`** (finite) |
| Nonzero adapter gradient tensors | **`72`** |
| Peak VRAM (`batch_size=8`) | **`6.7934 GiB`** / `14.56 GiB` T4 |
| Total / Trainable parameters | **`245,273,856`** / **`3,538,944` (`1.4429%`)** |
| Batch / Grad Accum / Effective | `8` / `2` / `16` |
| OOM backoff triggered | `False` |
| Max label length (train / val) | `381` / `277` (limit `448`, **0 overflows**) |

- **Phase 3C streaming update:** Replaced `batches_list = list(loader)` with streaming `iter(loader)` per accumulation window (constant batch RAM, exact `w_size` scaling incl. final incomplete window, `scaler.unscale_` before clipping, GradScaler-guarded LR stepping, fail-fast OOM).

## 7. Actual Phase 3C Full Kaggle Training Results (Measured Dec 26, 2026)

| Epoch | Train Loss | Val Loss | Val Norm WER | Val Norm CER | Val Raw WER | Selected |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 (Zero-Shot Baseline) | — | — | 66.8084% | 33.3346% | 71.4711% | Baseline |
| 1 | 1.2736 | 0.6506 | 198.22% | 163.86% | 193.23% | — |
| 2 | 0.5575 | 0.5460 | 50.06% | 26.53% | 54.75% | — |
| **3** | **0.4660** | **0.5083** | **46.6346%** | **25.7272%** | **51.52%** | **Best (Locked Rule)** |
| 4 | 0.4251 | 0.4956 | 47.36% | 24.59% | 52.97% | — |
| 5 | 0.4089 | 0.4943 | 46.84% | 23.68% | 52.52% | Early stop (patience 2) |

- **Total runtime:** `2,143.1 s` (~35.7 min) | **Peak VRAM:** `7.94 GiB` / `14.56 GiB` Tesla T4
- **Optimizer updates:** `664` successful, **`1`** skipped by GradScaler overflow guard (`665` total windows across 5 epochs)
- **Best checkpoint (strictly lowest normalized validation WER):** **Epoch 3** (`46.6346%` norm WER, `25.7272%` norm CER, `amp_fp16` during training loop — **to be re-verified in pure FP16 during Phase 3D**).
- **Note on Epoch 4–5 CER vs. WER:** Validation loss and CER continued improving slightly after Epoch 3 (`25.73% → 24.59% → 23.68%`), while normalized WER fluctuated slightly above Epoch 3 (`46.63% → 47.36% → 46.84%`). Under the pre-registered selection rule, **Epoch 3 is strictly retained** (Epoch 5 is NOT selected).

### Epoch 1 Degradation — Factual Investigation & Hypotheses (Unconfirmed)

- **Observed facts:** At Epoch 1, cross-entropy `val_loss` already fell to `0.6506` while autoregressive greedy `norm_WER` spiked to `198.22%` (`norm_CER = 163.86%`), then recovered sharply at Epoch 2 (`50.06%` WER / `26.53%` CER). Notice `WER > 100%` requires heavy insertions/loops exceeding reference length.
- **Unconfirmed hypotheses (cannot be confirmed without saved Epoch 1 prediction texts):**
  1. *Autoregressive repetition/EOS miscalibration:* Early LoRA updates (`lr=1e-4` warmup) may shift decoder output distributions before EOS stopping probabilities stabilize, producing runaway loops up to `max_new_tokens=225` (similar to the 21 loops already seen in the zero-shot baseline diagnostics).
  2. *Exposure bias:* Teacher-forced `val_loss` measures next-token probability given gold prefixes, so it can improve smoothly even when free-running greedy decoding spirals.
  3. *Not persisted per-epoch predictions:* Phase 3C logged aggregate epoch metrics without dumping Epoch 1 text outputs, so root cause remains a hypothesis rather than a verified claim (document honestly as a limitation in the final report).

## 8. Actual Phase 3D Verified Results (Pure FP16, Epoch 3 — Dec 26, 2026)

| Metric | Zero-Shot Baseline (Val, 239) | Fine-Tuned Epoch 3 (Val, 239) | Δ (pp) | Rel. Reduction |
| :--- | :---: | :---: | :---: | :---: |
| **Normalized WER (Primary)** | 66.8084% | **46.7086%** | **-20.0998 pp** | **-30.09%** |
| **Normalized CER (Primary)** | 33.3346% | **25.7383%** | **-7.5963 pp** | **-22.79%** |
| Raw WER (Secondary) | 71.4711% | 51.5715% | -19.8996 pp | -27.84% |
| Raw CER (Secondary) | 34.3690% | 27.0516% | -7.3174 pp | -21.29% |

- **JiWER cross-check:** `all_match = True` | **Eval time:** `112.076 s` | **Peak VRAM:** `0.9942 GiB` (pure `torch.float16`, identical decoding to Phase 2).
- **Adapter SHA-256 prefix:** `5a75ef383ddc2122` | **Exported ZIP:** `/kaggle/working/HindiASR_phase3_artifacts.zip`.
- **Diagnostic shift (Baseline → Epoch 3):** Repetition loops **`21 → 2`** (-90.5%); near-truncation **`29 → 14`** (-51.7%).
- **Anomaly flagged for investigation (no model change):** **`Latin presence: 2 → 134`** out of 239 validation predictions. Phase 4 runs a **validation-only** token/character breakdown of `finetuned_val_predictions.jsonl` vs. references (and counts-only test reporting) without tuning or changing Epoch 3.

## 9. Next Phase

- **Phase 4:** Final held-out test evaluation on all 418 official test recordings (plus 417 short-form comparison) using the frozen Epoch 3 adapter — see [PHASE_4_REPORT.md](PHASE_4_REPORT.md).
