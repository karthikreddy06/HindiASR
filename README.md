# HindiASR

Reproducible, ₹0-budget fine-tuning and evaluation of `openai/whisper-small` with LoRA for Hindi Automatic Speech Recognition (ASR), submitted for the **MySivi AI** Applied AI Technical Hiring Assignment.

## Public Links

> **Status:** Final research report, charts, code, tests, and standalone Kaggle Phase 5 demo cell are complete. Populate the live links below after running Phase 5 and recording the demo video.

- **Public Kaggle Notebook:** `[PENDING — Set Kaggle notebook Public & paste URL]`
- **Real-Audio Demonstration Video (3–5 min):** `[PENDING — Record Phase 5 demo, upload Unlisted/Public & paste URL]`
- **Final Research Report:** [docs/HindiASR_Final_Report.pdf](docs/HindiASR_Final_Report.pdf) | [docs/HindiASR_Final_Report.docx](docs/HindiASR_Final_Report.docx) (editable)

## Key Verified Results (Held-Out FLEURS Hindi Test, `N = 418`, Pure FP16)

Frozen Epoch 3 LoRA adapter (`r=32`, `alpha=64`, `q_proj`/`v_proj`, **3.54M trainable = 1.4429%**, SHA-256 prefix **`5a75ef383ddc2122`**):

| Metric | Zero-Shot Baseline | LoRA Epoch 3 | Absolute Δ | Rel. Reduction | Paired Bootstrap 95% CI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Normalized WER (Primary)** | 66.4246% | **47.9857%** | **−18.4389 pp** | **−27.76%** | **`[14.64, 22.87]` pp** |
| **Normalized CER (Primary)** | 33.7854% | **27.1353%** | **−6.6501 pp** | **−19.68%** | **`[3.42, 10.23]` pp** |
| Raw WER (Secondary) | 71.2837% | 52.3898% | −18.8939 pp | −26.51% | — |
| Raw CER (Secondary) | 34.7811% | 28.2966% | −6.4845 pp | −18.64% | — |
| Short-Form Norm WER (`N = 417`) | 66.0653% | 47.8498% | −18.2155 pp | −27.57% | JiWER `all_match=True` |
| Long-Form Norm WER (`N = 1`, 30 s chunks) | 118.31% | 67.61% | −50.70 pp | −42.85% | Included in `N = 418` |

- **Diagnostics (Baseline → Epoch 3):** Repetition loops **`32 → 2`** (−93.8%) | Near-truncation **`57 → 30`** (−47.4%) | **Unwanted Latin script presence `7 → 241`** (e.g., validation tokens `absolvi`, `prend`, `absolute` — reported transparently without test tuning).
- **Phase 5 Real-Audio Demo:** Ready in notebook cell `phase5-demo` (4 clips: `clip1_clean.wav`–`clip4_noise.wav`, provisional references marked until verified against recordings; raw voice files excluded from Git/ZIP for privacy).

## Repository Structure

```text
HindiASR/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── HindiASR_Finetuning.ipynb     # End-to-end self-contained Kaggle notebook (Phases 1–5 + recovery)
├── src/
│   ├── normalization.py              # Lossless Devanagari NFC normalization (training & eval tiers)
│   ├── audio.py                      # SoundFile decoding, mono/16 kHz, validation, SHA-256, chunking
│   ├── dataset_audit.py              # Schema, duplicate, overlap & conditional speaker checks
│   ├── metrics.py                    # Corpus WER/CER edit counts, error reduction, paired bootstrap CI
│   ├── preprocessing.py              # Pinned HF Parquet URL loader & JSONL manifest writer
│   ├── baseline_eval.py              # Validation-only FP16 baseline evaluation w/ OOM backoff
│   └── finetuning.py                 # Diagnostics, BOS/label checks, LoRA helpers, GradScaler guards
├── tests/                            # 42 CPU-compatible stdlib unit tests (no GPU/HF install required)
└── docs/
    ├── HindiASR_Final_Report.pdf     # Single submission research report (PDF)
    ├── HindiASR_Final_Report.docx    # Editable submission report (DOCX)
    ├── assets/                       # Verified 200-DPI charts generated from measured results
    ├── PHASE_0_REPORT.md … PHASE_4_REPORT.md
    ├── PHASE_5_DEMO_SCRIPT.md        # Exact 3–5 min video script & recording checklist
    ├── RESEARCH.md
    ├── EXPERIMENTAL_PROTOCOL.md
    └── IMPLEMENTATION_PLAN.md
```

## Quick Reproducibility

1. **Run local CPU unit tests (zero ML installs required):**
   ```powershell
   py -3.12 -m unittest discover -s tests -v
   ```
   Verified result: **42 / 42 PASSED**.
2. **Reproduce on Kaggle Free GPU (`T4 x2`, Internet On):**
   Import [notebooks/HindiASR_Finetuning.ipynb](notebooks/HindiASR_Finetuning.ipynb), verify CUDA PyTorch is preserved, and run Sections 1–5 (pinned `openai/whisper-small @ 973afd24965f72e36ca33b3055d56a652f456b4d`, `google/fleurs` `hi_in` `@ d5f215a493cfee7cb1c6cf53fca907904cd02f61`).
3. **Attribution & Licenses:**
   - Google FLEURS (*Conneau et al., 2022, arXiv:2205.12446*) — **CC-BY-4.0**.
   - OpenAI Whisper Small (*Radford et al., 2022, arXiv:2212.04356*) — **Apache-2.0** (HF card) / **MIT** (OpenAI repo).
