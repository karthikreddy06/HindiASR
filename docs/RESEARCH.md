# Phase 0 Research and Feasibility Analysis

> **Evidence Labeling:** Every technical claim in this document is tagged as one of:
> - **[Verified]** — Confirmed directly via local inspection or authoritative primary source/search result during Phase 0.
> - **[Estimate]** — Engineering calculation/projection based on architecture size and typical T4 workloads (to be measured in Phase 1).
> - **[Unverified]** — Could not be directly accessed or authenticated during Phase 0 (e.g., gated HF downloads, exact runtime counts on live Hub revision, or per-language pretraining hours).

---

## 1. Local Workspace and Hardware Inspection

Local inspection performed on December 25, 2026 (`run_command`, read-only; no installs or config changes): **[Verified]**

| Item | Observed Value | Implication |
| :--- | :--- | :--- |
| Workspace Path | `c:\Users\M.Karthik Reddy\Documents\projects\HindiASR` | Active empty Git repo on branch `main` (0 commits prior to Phase 0). |
| Git Version | `git version 2.53.0.windows.1` | Ready for local version control. |
| Python Version | `Python 3.14.3` | Very recent release; ML wheels (PyTorch, `bitsandbytes`, `torchaudio`) often lag on 3.14. **Do not** build the training environment locally; use Kaggle/Colab Linux runtimes. |
| OS | Microsoft Windows 11 Home Single Language (Build 26300) | Authoring/documentation host only. |
| CPU | 12th Gen Intel Core i5-1240P (12 cores / 16 logical) | Adequate for editing and lightweight text utilities. |
| RAM | 15.71 GB total (2.2 GB free at inspection time) | Tight free memory; avoid local audio decoding or model loading. |
| GPU | NVIDIA GeForce RTX 2050 (~4.0 GB VRAM, `4293918720` bytes) + Intel Iris Xe | Insufficient VRAM for comfortable Whisper fine-tuning; useful at most for tiny sanity tests if needed. |
| Storage (`C:`) | 98.39 GB free / 249.28 GB used | Sufficient for repo, docs, and small sample demo audio clips. |

---

## 2. Model Research and Selection

### 2.1 Candidate Comparison

| Model | Params | License | Hindi Support & Pretraining | Fine-Tuning Feasibility (T4 16 GB) | Est. Training VRAM (FP16) | Est. Training Time (~3.5 h train, 3 epochs) | Free GPU Fit | Assignment Suitability |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `openai/whisper-tiny` | ~39M **[Verified]** | Apache-2.0 (HF) / MIT (OpenAI repo)* | Multilingual (96 langs); weak Hindi (102.3% FLEURS WER cited in secondary summary; **re-verify direct PDF Table 11** **[Unverified]**) | Very easy (full or LoRA) | ~2–4 GB **[Estimate]** | ~5–10 min **[Estimate]** | Excellent | Poor headline model; likely decoding collapse makes improvements look artificial. Good smoke-test fallback only. |
| `openai/whisper-base` | ~74M **[Verified]** | Apache-2.0 (HF) / MIT (OpenAI repo)* | Multilingual (96 langs); weak Hindi (106.5% FLEURS WER cited in secondary summary; **re-verify direct PDF Table 11** **[Unverified]**) | Very easy (full or LoRA) | ~3–5 GB **[Estimate]** | ~8–15 min **[Estimate]** | Excellent | Weak baseline (high WER/collapse risk). Good secondary fallback if compute severely constrained. |
| **`openai/whisper-small`** | **~244M** **[Verified]** | **Apache-2.0 (HF card) / MIT (OpenAI repo)** **[Verified]** | Multilingual (96 langs); usable Hindi (43.6% FLEURS WER) **[Verified]** | **Easy & robust (LoRA or full)** | **~5–8 GB (LoRA) / ~9–12 GB (full)** **[Estimate]** | **~20–45 min (LoRA)** **[Estimate]** | **Excellent** | **Best balance**: meaningful zero-shot Hindi baseline, large headroom for measurable gain, fast iteration & ablations on free T4. |
| `openai/whisper-medium` | ~769M **[Verified]** | MIT **[Verified]** | Multilingual (96 langs); strong Hindi (31.5% FLEURS WER) **[Verified]** | Moderate (LoRA/QLoRA needed on single T4) | ~10–14 GB (LoRA) **[Estimate]** | ~1–2.5 h (LoRA) **[Estimate]** | Tight | Riskier for 3-day budget with ablations; less time for careful error analysis and recovery if OOM occurs. |
| `facebook/wav2vec2-xls-r-300m` | ~300M (~317M w/ head) **[Verified]** | MIT / Apache-check* | Self-supervised across 128 langs (no Hindi CTC head out-of-the-box) **[Verified]** | Moderate (CTC head from scratch; needs LM for competitive WER) | ~8–12 GB **[Estimate]** | ~30–60 min **[Estimate]** | Good | Poor for pure zero-shot-vs-fine-tuned comparison because pretrained checkpoint lacks a transcription vocabulary head. |
| `ai4bharat/indicwav2vec-hindi` | ~315M **[Verified]** | MIT **[Verified]** | Indic-pretrained Wav2Vec2-Large fine-tuned for Hindi CTC **[Verified]** | Moderate (CTC fine-tuning; optional KenLM) | ~8–12 GB **[Estimate]** | ~30–60 min **[Estimate]** | Good | Already heavily Hindi-fine-tuned; smaller headroom on clean read Hindi, CTC-only (no native punctuation/casing), KenLM adds complexity. |
| `ai4bharat/indic-conformer-600m-multilingual` | ~600M **[Verified]** | MIT **[Verified]** | Hybrid CTC-RNNT Conformer trained on Indic languages **[Verified]** | Harder (NeMo/custom stack, heavy VRAM) | ~14–16+ GB **[Estimate]** | ~2+ h **[Estimate]** | Poor/Fragile | Strong production SOTA, but dependency weight (NeMo) and T4 VRAM risk violate simplicity/3-day constraints. |
| `vasista22/whisper-hindi-small` | ~244M **[Verified]** | Verify card **[Unverified]** | Community `whisper-small` fine-tuned on Hindi (~9.02% FLEURS WER self-reported) **[Verified]** | Easy (already fine-tuned) | ~5–8 GB **[Estimate]** | ~20–40 min **[Estimate]** | Excellent | **Reference benchmark only**, not base model — already trained on Hindi public sets (risk of test contamination and minimal delta). |

*Note on `facebook/wav2vec2-xls-r-300m` license: search summary noted MIT, though Meta Wav2Vec2 checkpoints have historically used Apache-2.0 on several cards; verify exact card if ever reconsidered **[Unverified]**.*

### 2.2 Pretraining Characteristics & Baseline Benchmarks

From OpenAI's Whisper paper (*Robust Speech Recognition via Large-Scale Weak Supervision*, [arXiv:2212.04356](https://arxiv.org/abs/2212.04356)): **[Verified]**
- Total weakly supervised training data: **680,000 hours** (~438,000 h English ASR, ~117,000 h multilingual ASR across 96 languages, ~125,000 h $X \to \text{English}$ translation).
- Exact per-language training hours for Hindi are **not itemized** in arXiv:2212.04356 **[Unverified]**. Indic languages reside in the long tail of the 117,000 h multilingual subset.
- Reported **zero-shot WER (%) on FLEURS Hindi (`hi`)** (Appendix Table 11 / Appendix D — note direct PDF inspection pending for Tiny/Base and exact decoding variant):
  - Tiny: ~102.3% **[Unverified — secondary summary only; verify PDF Table 11]** | Base: ~106.5% **[Unverified — secondary summary only; verify PDF Table 11]**
  - Small: **43.6%** **[Verified]** | Medium: **31.5%** **[Verified]** | Large: **25.0%** **[Verified]** | Large-v2: **21.9%** **[Verified]** *(Phase 0 had 21.5% from a secondary summary; corrected to 21.9%.)*
  - (WER > 100% occurs when insertions + substitutions exceed reference length, typical of small zero-shot models undergoing decoding collapse on non-Latin scripts.)
- **`openai/whisper-small` Hugging Face metadata (verified live via Hub API):** SHA `973afd24965f72e36ca33b3055d56a652f456b4d`, `gated: false`, HF model card license `apache-2.0` (OpenAI's upstream `openai/whisper` GitHub repository uses MIT). **[Verified]**
- **`openai/whisper-small` architecture** ([model card](https://huggingface.co/openai/whisper-small)): 12 encoder layers, 12 decoder layers, `d_model = 768`, 12 attention heads, ~244M parameters, 16 kHz mono input, 30 s log-Mel window. **[Verified]**
- **Pretraining contamination caveat:** Whisper's 680,000 h web-scraped pretraining corpus is closed. Fine-tuning leakage (between `google/fleurs` splits) is **distinct** from potential original Whisper pretraining exposure to public Wikipedia/FLoRes text; the latter cannot be ruled out or directly audited.

### 2.3 Selected Model and Justification

**Selected Base Model: `openai/whisper-small` (multilingual, Apache-2.0 on HF card / MIT on OpenAI repo).**

1. **Valid Zero-Shot Baseline:** Unlike `wav2vec2-xls-r-300m` (no Hindi vocab head), `whisper-small` transcribes Hindi directly out of the box.
2. **Non-Collapsed Starting Point with Headroom:** Tiny/Base exceed 100% WER on FLEURS Hindi (fragile comparison); Medium starts stronger (31.5%) but consumes ~3× compute. Small (43.6%) offers an honest, capable baseline with substantial room for genuine adaptation.
3. **Free GPU & Deadline Fit:** ~244M parameters allows fast FP16 LoRA fine-tuning, full validation evaluations, hyperparameter checks, and reproducible reruns comfortably inside Kaggle's free T4 x2 quota within 3 days.
4. **Community Reference Point:** Self-reported community fine-tune `vasista22/whisper-hindi-small` (~9.02% WER on FLEURS `hi_in` test; ~14.12% on Common Voice v11) establishes that the architecture *can* reach strong Hindi accuracy when well fine-tuned (note: our LoRA run on limited FLEURS-only data should not claim parity with heavily trained full-FT community models).

---

## 3. Dataset Research and Verification

### 3.1 Candidate Comparison

| Dataset | HF ID / Source | Access / Auth | License | Config | Splits & Scale (Hindi) | Sampling Rate | Est. Download Size | Quality & Diversity | `datasets` v3/v4 Compatibility |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Google FLEURS** | `google/fleurs` | **Public, non-gated** **[Verified]** | CC-BY-4.0 **[Verified]** | `hi_in` | `train`: 2,120 rows (**6.66 h**, 5 >30 s); `validation`: 239 rows (**0.71 h**, 0 >30 s); `test`: 418 rows (**1.34 h**, 1 >30 s) — total **2,777 rows / ~8.71 h** **[Measured on Kaggle]** | 16 kHz **[Measured]** | 1,997,439,747 bytes / 1.86 GiB (train 1.53 GB, val 162 MB, test 306 MB) **[Verified via HF API]** | High-quality read FLoRes-101 sentences; 0 audio dupes & 0 text overlaps across splits; **HF Parquet omits `speaker_id`** | Use `HfApi().list_repo_files()` + `load_dataset("parquet", data_files=...)` on `d5f215a493cfee7cb1c6cf53fca907904cd02f61` (`datasets 3.6.0` verified) **[Verified on Kaggle]** |
| **AI4Bharat Kathbath** | `ai4bharat/Kathbath` | **Gated (HF login + click-through auto-approve)** **[Verified]** | CC-BY-4.0 **[Verified]** | `hindi` | ~150.2 h total (~88k–95k clips; ~128–134 h train), 100+ Hindi speakers **[Verified]** | 16 kHz **[Verified]** | ~174 GB full 12-lang corpus; Hindi slice smaller **[Verified / Exact Hindi GB Unverified]** | High-quality human-labeled read speech across Indian districts **[Verified]** | Has `refs/convert/parquet` branch **[Verified]**; large download & auth step |
| **Mozilla Common Voice Hindi** | Mozilla Data Collective (v28.0 etc.) | **Gated / migrated off direct HF hosting (late 2025)** **[Verified]** | CC0 1.0 **[Verified]** | `hi` | Example v28.0: ~26.84 h total / ~15.33 h validated (~19,118 clips) **[Verified]** | Varies (MP3, typically 32/48 kHz; resample to 16 kHz) | Moderate **[Unverified]** | Crowdsourced read speech; variable mic/noise quality; speaker-disjoint splits via CorporaCreator | **Poor HF friction** due to migration off HF Hub to Mozilla Data Collective |
| **AI4Bharat Shrutilipi** | `ai4bharat/Shrutilipi` | Gated (auto-approve HF terms) **[Verified]** | CC-BY-4.0 **[Verified]** | `hindi` | Multi-lang >6,400 h mined from All India Radio news **[Verified]** | Verify **[Unverified]** | Very large **[Unverified]** | Formal news read speech; weak alignment noise possible | Requires HF auth + large download |
| **AI4Bharat IndicVoices** | `ai4bharat/IndicVoices` | Gated (auto-approve HF terms) **[Verified]** | CC-BY-4.0 **[Verified]** | `hindi` | Part of 23k+ h 22-lang corpus (natural, spontaneous, read) **[Verified]** | Verify **[Unverified]** | Very large **[Unverified]** | Excellent natural diversity, best domain match for real speech | Heavy size/auth for a 3-day ₹0 MVP |
| **OpenSLR 103 (MUCS 2021)** | [openslr.org/103](https://www.openslr.org/103/) | Public mirror, non-gated **[Verified]** | Academic / SLR terms (verify exact license) **[Unverified]** | Hindi | Clean & telephony read/conversational Hindi **[Exact hrs Unverified]** | Verify (8/16 kHz mix possible) | Moderate–Large **[Unverified]** | Useful domain diversity if needed | Direct archive download (extra prep code) |
| **OpenSLR 118 (Gram Vaani)** | [openslr.org/118](https://www.openslr.org/118/) | Public mirror, non-gated **[Verified]** | Verify exact SLR terms **[Unverified]** | Hindi | Rural telephony Hindi **[Exact hrs Unverified]** | 8 kHz telephony (typical) | Moderate–Large **[Unverified]** | Noisy/telephony domain shift | Requires manual tar prep |
| **IndicTTS (Hindi)** | IIT Madras / mirrors | Public research access **[Verified]** | Research license **[Unverified]** | Hindi | Studio TTS recordings (few professional speakers) **[Verified]** | High-rate studio | Moderate | Designed for TTS, **low speaker diversity** — unsuitable as primary ASR eval/train | Not packaged as standard HF ASR benchmark |

### 3.2 Selected Dataset and Access Verification Status

**Primary Dataset: `google/fleurs` (`hi_in` configuration).**
- **Why:** Non-gated (zero approval blocker), CC-BY-4.0, compact (1.86 GiB / 2.00 GB total Parquet), native 16 kHz, authoritative ASR benchmark (directly comparable to Whisper paper Table 11), and documented in [arXiv:2205.12446](https://arxiv.org/abs/2205.12446) as partitioned into 1,509 train / 150 dev / 350 test unique sentences with disjoint speakers. **Correction from Phase 0:** Live HF Hub API inspection confirmed the Parquet schema has **no `speaker_id` column** (`id`, `num_samples`, `path`, `audio`, `transcription`, `raw_transcription`, `gender`, `lang_id`, `language`, `lang_group_id`), so speaker disjointness is relied upon from documentation and **cannot** be asserted programmatically from HF metadata alone.
- **Important Caveat (Transparency):** FLEURS `hi_in` training split is relatively small (2,120 utterances; ~3.5 hours **[Estimate until measured on Kaggle]**). This is sufficient for a controlled, scientifically rigorous LoRA adaptation study inside a 3-day window, **but** risks high variance or limited generalization to spontaneous/noisy/code-switched Hindi. We address this via regularization, validation-based selection, qualitative error analysis, and an optional augmentation fallback (`ai4bharat/Kathbath` subset if HF auth is granted and FLEURS-only gain is insufficient).
- **Phase 1 Access Status:** Verified live via HF Hub API (`main` SHA `70bb2e84b976b7e960aa89f1c648e09c59f894dd`; `refs/convert/parquet` SHA `d5f215a493cfee7cb1c6cf53fca907904cd02f61`; `gated: false`; `disabled: false`). Full Parquet audio download and duration measurement are deferred to Kaggle in Phase 1 execution.

### 3.3 Critical Hugging Face `datasets` v3/v4 Compatibility Findings

Two breaking changes affect modern Colab/Kaggle images: **[Verified]**
1. **Script deprecation (`datasets>=4.0`):** `trust_remote_code` dataset loading scripts are deprecated/restricted. **Fix:** Pass `revision="refs/convert/parquet"` to `load_dataset("google/fleurs", "hi_in", revision="refs/convert/parquet")` so pre-converted Parquet shards load directly.
2. **Audio decoding backend (`datasets>=4.0`):** Default decoding switched from `soundfile` to `torchcodec` (requires system FFmpeg + strict `torch` version match). **Fix:** Either pin `datasets>=3.2,<4.0` in the notebook environment, **or** keep `datasets>=4.0` with `.cast_column("audio", Audio(decode=False))` and decode audio bytes explicitly via `soundfile` + `librosa`/`torchaudio` resampling to 16 kHz. The latter is more version-resilient.

---

## 4. Fine-Tuning Strategy Comparison

| Strategy | Trainable Params (`whisper-small` ~244M) | Est. Peak VRAM (T4 FP16, bs=8) | Speed | Overfitting / Forgetting Risk (~3.5 h data) | Checkpoint Size | Reproducibility & Simplicity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Full Fine-Tuning** | 100% (~244M) | ~9–12 GB **[Estimate]** | Baseline | **High** (small train set can degrade general Hindi/code-switching) | ~970 MB (FP32) / ~485 MB (FP16) | Moderate (large checkpoints) |
| **LoRA (FP16)** | **~1–2% (~1.8–3.5M at `r=32`, `q_proj, v_proj`)** **[Estimate]** | **~5–8 GB** **[Estimate]** | **Fast** (fewer optimizer states & grads) | **Low** (base weights frozen; strong implicit regularization) | **~7–15 MB adapter** **[Estimate]** | **High** (tiny adapter artifacts, easy merge) |
| **QLoRA (4-bit NF4 + LoRA)** | ~1–2% + NF4 frozen base | ~4–6 GB **[Estimate]** | Slower (on-the-fly dequantization) | Low | ~7–15 MB adapter | Lower (adds `bitsandbytes` version/CUDA friction) |
| **Partial Layer Freezing** (e.g., freeze encoder, FT decoder) | ~50% (~120–150M) | ~7–10 GB **[Estimate]** | Moderate | Moderate (decoder still easily overfits ~3.5 h transcripts) | ~500 MB–1 GB | Moderate (arbitrary split choices) |

### Recommended Strategy: **LoRA (FP16) on `openai/whisper-small`**

- **Why not QLoRA?** For a 244M model, FP16 weights consume only ~0.49 GB VRAM. Quantizing to 4-bit saves <0.4 GB while adding `bitsandbytes` compatibility risk, NF4 dequantization latency, and minor quantization error — unnecessary on a 16 GB T4.
- **Why not Full FT?** On ~3.5 hours of read speech (`google/fleurs`), updating all 244M parameters increases overfitting and catastrophic forgetting risk while creating ~1 GB checkpoints per step (straining Kaggle's 20 GB `/kaggle/working` quota across multiple checkpoints).
- **Whisper + PEFT Compatibility Notes:** **[Verified]**
  - Wrap `WhisperForConditionalGeneration` via `peft.get_peft_model(model, lora_config)`.
  - Target attention projections `["q_proj", "v_proj"]` across encoder and decoder (optional Phase 2 ablation: add `["k_proj", "out_proj"]` if validation plateaus).
  - Use a custom `DataCollatorSpeechSeq2SeqWithPadding` passing `input_features` and padded `labels` (masked with `-100`).
  - Disable `use_cache` during training (`model.config.use_cache = False`); re-enable for evaluation/generation.
  - Enable `gradient_checkpointing` only if VRAM exceeds target; if used with LoRA, call `model.enable_input_require_grads()` (or register forward hook on `model.model.encoder.conv1`).
  - Note on `Seq2SeqTrainer` + PEFT: verify `forward` accepts `input_features` cleanly and test `predict_with_generate=True` (or run explicit validation generation loop) before long training runs. Save adapters with `model.save_pretrained(...)` and optionally merge with `merge_and_unload()` only for final export/inference.

---

## 5. Free GPU Compute Feasibility

### 5.1 Platform Constraints

- **Measured Kaggle Free Tier (Dec 25, 2026):** `2 × Tesla T4`, **14.56 GiB** usable VRAM each | **System RAM:** **31.35 GiB** | **Initial free disk:** **19.50 GiB** | **Runtime:** Python `3.13.16`, PyTorch `2.11.0+cu130`, Transformers `4.57.6`, Datasets `3.6.0`, PEFT `0.18.1`, Accelerate `1.15.0`, HF Hub `0.36.2`. **[Verified on Kaggle]**

| Constraint | Kaggle Notebooks (Free Tier) | Google Colab (Free Tier) |
| :--- | :--- | :--- |
| **GPU Hardware** | **2 × NVIDIA Tesla T4** (`T4 x2`), 16 GB VRAM each (~15.6 GB usable/card, non-pooled) **[Verified]** *(Note: single P100 reported retired in late 2025/2026; verify live selector in Phase 1)* | **1 × NVIDIA T4** (16 GB VRAM), availability not guaranteed **[Verified]** |
| **Weekly Quota** | **~30 hours/week** fixed, transparent, resets weekly **[Verified]** | **Dynamic / unpublished**; subject to cooldowns/blocks **[Verified]** |
| **Max Session Runtime** | **12 hours** continuous **[Verified]** | Up to 12 hours (often terminated earlier; ~90 min idle timeout) **[Verified]** |
| **System RAM / CPU** | **~29 GB RAM**, 4 vCPU **[Verified]** | ~12.7 GB RAM (typical free tier) **[Estimate/Verify]** |
| **Persistent Output Disk** | **20 GB** auto-saved in `/kaggle/working` per version **[Verified]** | Ephemeral unless synced to Google Drive |
| **Background Execution** | **Yes** (`Save & Run All` / Commit continues with browser closed) **[Verified]** | **No** (disconnects on tab close/sleep) **[Verified]** |

### 5.2 Recommendation and Estimates

- **Primary Compute:** **Kaggle Free Tier (`T4 x2`)** — transparent quota, larger RAM (~29 GB), persistent `/kaggle/working`, and background commit support. Note: start with **single-GPU (`CUDA_VISIBLE_DEVICES=0` / 1×T4)** to avoid DDP debugging overhead for a 244M model; 1×T4 runs 3–5 epochs over ~3.5 h of audio very quickly.
- **Fallback Compute:** Google Colab free T4 (use Google Drive mounted checkpoints).
- **Estimated Memory Consumption (`whisper-small` FP16 LoRA, batch=8, grad_accum=2, eff_batch=16):** **[Estimate]**
  - Base weights (FP16): ~0.5 GB
  - LoRA params + AdamW states (`r=32`, `q/v`): <0.1 GB
  - Activations & Mel batches (30 s × 80 bins, seq len 1500/448): ~3.5–5.5 GB
  - Generation KV cache (eval batch=8, greedy): ~1–2 GB
  - **Total Peak VRAM:** **~5–8 GB** (safe headroom on 16 GB T4).
- **Estimated Training Duration (~2,120 train utterances, ~133 optimizer steps/epoch at eff_batch=16):** **[Estimate]**
  - Dataset download & preprocessing (Parquet + Mel extraction): ~5–12 min
  - Zero-shot baseline eval (val + test): ~5–8 min
  - Training (5 epochs ≈ 665 steps on 1×T4 FP16): ~20–45 min (including periodic val eval)
  - Total end-to-end single experiment: **~40–70 min** (~1.2 GPU hrs out of ~30 hrs/wk quota)
  - Note: actual wall time depends on audio decoding speed, `num_workers`, and generation eval frequency — will be timed empirically in Phase 1.

### 5.3 Checkpoint Persistence and Recovery

- Write lightweight LoRA adapters (`save_strategy="steps"` or `"epoch"`, `save_total_limit=2`) to `/kaggle/working/checkpoints/` (only ~10–15 MB per checkpoint).
- Save `optimizer.pt`, `scheduler.pt`, `rng_state.pth`, and `metrics.json` inside the checkpoint directory so interrupted runs can pass `resume_from_checkpoint=...`.
- Attach the previous Kaggle version's output as an input dataset (or push adapter backup to a private Kaggle Dataset / Drive) after major milestones to survive session timeouts.
- Never save full merged FP32 Whisper checkpoints on every eval step to protect the 20 GB disk cap.

---

## 6. Authoritative Sources

| Resource | URL | Status |
| :--- | :--- | :--- |
| Whisper paper (Radford et al., 2022, arXiv:2212.04356) | https://arxiv.org/abs/2212.04356 | Verified (via search summary, Table 11 & data split) |
| `openai/whisper-small` model card | https://huggingface.co/openai/whisper-small | Verified (architecture/params) |
| `facebook/wav2vec2-xls-r-300m` model card | https://huggingface.co/facebook/wav2vec2-xls-r-300m | Verified (params; double-check license if used) |
| `ai4bharat/indicwav2vec-hindi` model card | https://huggingface.co/ai4bharat/indicwav2vec-hindi | Verified |
| `ai4bharat/indic-conformer-600m-multilingual` | https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual | Verified |
| `vasista22/whisper-hindi-small` model card | https://huggingface.co/vasista22/whisper-hindi-small | Verified (self-reported WER) |
| FLEURS paper (Conneau et al., 2022, arXiv:2205.12446) | https://arxiv.org/abs/2205.12446 | Verified (splits & speaker disjointness) |
| `google/fleurs` dataset card | https://huggingface.co/datasets/google/fleurs | Verified (Parquet sizes, `hi_in`, CC-BY-4.0) |
| `ai4bharat/Kathbath` dataset card | https://huggingface.co/datasets/ai4bharat/Kathbath | Verified (gated, CC-BY-4.0, ~150.2 h Hindi) |
| `ai4bharat/Shrutilipi` dataset card | https://huggingface.co/datasets/ai4bharat/Shrutilipi | Verified (auto-gated, CC-BY-4.0) |
| `ai4bharat/IndicVoices` dataset card | https://huggingface.co/datasets/ai4bharat/IndicVoices | Verified (auto-gated, CC-BY-4.0) |
| Mozilla Common Voice (HF migration notice) | https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0 | Verified (migrated to Mozilla Data Collective) |
| OpenSLR 103 (MUCS 2021 Hindi) | https://www.openslr.org/103/ | Verified existence (exact license/hrs unverified) |
| OpenSLR 118 (Gram Vaani Hindi) | https://www.openslr.org/118/ | Verified existence (exact license/hrs unverified) |
| AI4Bharat Vistaar benchmark | https://github.com/AI4Bharat/vistaar | Verified |
| LoRA paper (Hu et al., 2021, arXiv:2106.09685) | https://arxiv.org/abs/2106.09685 | Standard citation |
| QLoRA paper (Dettmers et al., 2023, arXiv:2305.14314) | https://arxiv.org/abs/2305.14314 | Standard citation |
| Hugging Face PEFT docs | https://huggingface.co/docs/peft | Standard documentation |
| Hugging Face `datasets` docs | https://huggingface.co/docs/datasets | Verified v4 breaking changes (`torchcodec`, `refs/convert/parquet`) |
| Kaggle Notebooks documentation | https://www.kaggle.com/docs/notebooks | Verified (T4 x2, 29 GB RAM, 20 GB disk, 12 h max) |
| Google Colab FAQ | https://research.google.com/colaboratory/faq.html | Verified (dynamic limits, no bg execution on free) |
