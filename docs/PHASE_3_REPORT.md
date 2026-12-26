# Phase 3 Report — Hindi Whisper-Small LoRA Fine-Tuning Implementation

**Project:** HindiASR (MySivi AI Technical Hiring Assignment)
**Date:** December 26, 2026
**Status:** Implemented and unit-tested locally — **awaiting Kaggle GPU execution** (no training metrics fabricated).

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

## 4. Deliverables & Pending Execution

- Local modules: [src/finetuning.py](../src/finetuning.py) + [tests/test_finetuning.py](../tests/test_finetuning.py).
- Canonical notebook updated with Phase **3A, 3B, 3C, 3D** sections; Phase 4 test evaluation remains unimplemented.
- **Pending:** Actual Kaggle execution of Phase 3A–3D (do not cite training WER/CER until executed).
