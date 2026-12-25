# Phase 0 Report — Research and Feasibility Analysis

**Project:** HindiASR (MySivi AI Technical Hiring Assignment)
**Date:** December 25, 2026
**Target Submission:** December 27, 2026 | **Budget:** ₹0
**Status:** Complete — **Superseded by Phase 1 corrections noted below**

> [!NOTE]
> **Phase 1 Corrections Applied:**
> 1. `openai/whisper-small` HF model card license is **`apache-2.0`** (OpenAI's GitHub repo uses MIT); verified SHA `973afd24965f72e36ca33b3055d56a652f456b4d`.
> 2. `google/fleurs` (`hi_in`) HF Parquet schema contains **no `speaker_id` column** (`id`, `num_samples`, `path`, `audio`, `transcription`, `raw_transcription`, `gender`, `lang_id`, `language`, `lang_group_id`). Speaker-disjointness is documented in arXiv:2205.12446, not programmatically verifiable from Parquet metadata alone.
> 3. Whisper `large-v2` FLEURS Hindi WER corrected from `21.5%` to `21.9%`; Tiny/Base figures flagged pending direct PDF Table 11 check.
> 4. Audio durations (`~3.5 h / ~0.4 h / ~0.7 h`), GPU VRAM, and training duration remain **estimates** until measured on Kaggle.
> 5. Fine-tuning leakage (`train` vs. `val`/`test`) is distinct from closed Whisper pretraining contamination.

---

## Acceptance Criteria Checklist

### 1. Recommended Model and Justification
- **Selection:** `openai/whisper-small` (~244M parameters, Apache-2.0 on HF card / MIT on OpenAI repo, 12 enc / 12 dec layers, `d_model=768`, 12 heads).
- **Justification:** Provides a genuine zero-shot Hindi baseline (43.6% WER on FLEURS `hi` in arXiv:2212.04356 Table 11), avoiding Tiny/Base collapse (>100% WER) and Medium/IndicConformer compute overhead on free T4 GPUs. Community reference `vasista22/whisper-hindi-small` (~9.02% self-reported FLEURS WER) confirms strong Hindi ceiling for this architecture. Wav2Vec2 XLS-R lacks a pretrained Hindi CTC head, and IndicWav2Vec-Hindi is already heavily Hindi-trained.

### 2. Recommended Dataset and Verified Access Status
- **Primary Dataset:** `google/fleurs` (`hi_in` configuration, CC-BY-4.0, 16 kHz).
- **Access Status:** **Public, non-gated** (verified via HF docs/search; **not downloaded** in Phase 0). ~2.0 GB Parquet total (`train`: ~1.53 GB / 2,120 clips / ~3.5 h; `validation`: ~162 MB / 239 clips / ~0.4 h; `test`: ~306 MB / 418 clips / ~0.7 h).
- **Compatibility Finding:** `datasets>=4.0` deprecated remote loading scripts and switched audio decoding to `torchcodec` (FFmpeg-dependent). Phase 1 will load with `revision="refs/convert/parquet"` and either pin `datasets>=3.2,<4.0` or use `Audio(decode=False)` + `soundfile`.
- **Alternatives Assessed:** `ai4bharat/Kathbath` (`hindi`, CC-BY-4.0, ~150.2 h, auto-gated HF login — optional augmentation fallback); Mozilla Common Voice Hindi (CC0, migrated off direct HF hosting to Mozilla Data Collective); Shrutilipi/IndicVoices (auto-gated, too large for MVP); OpenSLR 103/118 (manual archive prep).

### 3. Proposed Training, Validation, and Test Strategy
- Use official `google/fleurs` (`hi_in`) splits (`train` / `validation` / `test`; speaker-disjoint per arXiv:2205.12446, not programmatically verifiable without `speaker_id`).
- Enforce Phase 1 automated checks: transcript overlap, canonical decoded waveform SHA-256 duplicates, duration (>30 s / <0.3 s), empty labels, token length (≤448), and conditional `speaker_id` check if present.
- Report **Raw** and **Primary Normalized** (NFC, strip ZWJ/ZWNJ/ZWSP/BOM, danda normalization, digit normalization, punctuation strip — **preserving Devanagari matras, halant, anusvara, chandrabindu, visarga, and nukta**) **WER & CER**, plus absolute/relative error reduction and paired bootstrap 95% CIs.
- Identical greedy decoding (`language="hi"`, `task="transcribe"`, `num_beams=1`, `do_sample=False`, `max_new_tokens=225`).
- Validation-only checkpoint selection (lowest primary normalized val WER; tie-break val CER). Test set strictly untouched until single final evaluation of baseline and winning checkpoint.

### 4. Recommended Fine-Tuning Method
- **LoRA (FP16)** via `peft` targeting `["q_proj", "v_proj"]` (`r=32`, `lora_alpha=64`, `lora_dropout=0.05`).
- Selected over **QLoRA** (minimal VRAM gain at 244M, avoids `bitsandbytes` friction and NF4 overhead), **Full FT** (high overfitting/forgetting risk on ~3.5 h data + ~1 GB checkpoints), and **Partial Freezing** (larger checkpoints, still prone to decoder overfitting).

### 5. Estimated GPU Requirements and Training Duration
- **Primary Environment:** Kaggle Notebooks Free Tier (`T4 x2`, 16 GB VRAM/card, 29 GB RAM, 4 vCPU, 20 GB `/kaggle/working`, ~30 h/wk quota, 12 h session max, background execution). Start on **1×T4**.
- **Estimated Peak VRAM:** **~5–8 GB** (FP16 LoRA, batch=8) — **[Estimate]**.
- **Estimated End-to-End Duration:** **~40–70 min** per full experiment (5–12 min data prep + 5–8 min baseline eval + 20–45 min 5-epoch training) — **[Estimate]**.
- **Local Machine:** Windows 11, Python 3.14.3, Git 2.53.0, i5-1240P, 15.71 GB RAM (2.2 GB free), RTX 2050 (4 GB VRAM), 98.39 GB free disk — authoring/Git only.

### 6. Initial Hyperparameters
- `fp16=True`, `r=32`, `lora_alpha=64`, `lora_dropout=0.05`, `target_modules=["q_proj", "v_proj"]`, `per_device_train_batch_size=8`, `gradient_accumulation_steps=2` (eff. batch 16), `lr=1e-4`, `warmup_ratio=0.10`, `weight_decay=0.01`, `num_train_epochs=5`, `eval_strategy="epoch"`, `save_strategy="epoch"`, `save_total_limit=2`, early stopping patience `2`, `SEED=42`.

### 7. Fallback Strategy
- **Compute/OOM Fallback:** Drop batch size to `4`/`2`, increase grad accum to maintain eff. batch 16, `r=16`, enable `gradient_checkpointing` with `enable_input_require_grads()`, or shift to Google Colab free single T4 with Drive checkpoints.
- **No-Improvement Fallback:** Single-factor validation ablations (`q,k,v,out`, `lr=5e-5/2e-4`), controlled `whisper-small` full-FT comparison (fits 16 GB T4), or append a small `ai4bharat/Kathbath` (`hindi`) / OpenSLR 103 slice strictly to `train`.

### 8. Outstanding Blockers
- **No hard blockers for Phase 1.** Minor items to verify live at Phase 1 start:
  1. Confirm Kaggle account GPU selector & remaining weekly quota (verify T4 x2 availability).
  2. Live download & exact row/speaker counts of `google/fleurs` (`hi_in`) on `refs/convert/parquet`.
  3. Optional only: Hugging Face account click-through terms if `ai4bharat/Kathbath` augmentation fallback is later needed.
  4. Record 3–5 independent Hindi real-audio clips (by Phase 3) for the demo video.

### 9. Files Created
- [README.md](../README.md)
- [docs/RESEARCH.md](RESEARCH.md)
- [docs/EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md)
- [docs/IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)
- [docs/PHASE_0_REPORT.md](PHASE_0_REPORT.md)

*(No code, notebooks, configs, weights, datasets, or extra files created. Nothing installed or pushed.)*

### 10. Phase 1 Readiness Status
- **READY FOR PHASE 1** pending user approval. Local Phase 0 documentation committed on branch `main`.
