# HindiASR

Reproducible, ₹0-budget fine-tuning and evaluation of `openai/whisper-small` with LoRA for Hindi Automatic Speech Recognition (ASR), submitted for the **MySivi AI** Applied AI Technical Hiring Assignment.

## Public Links

> **Status:** All experiments (Phases 0–5), reports, charts, tests, and submission ZIP are complete. Only the three live public URLs below remain pending.

- **Public Kaggle Notebook:** `[PENDING — Set notebook Public & paste Kaggle URL]`
- **Real-Audio Demonstration Video (3–5 min):** `[PENDING — Record Phase 5 demo, upload Unlisted/Public & paste URL]`
- **GitHub Repository:** `[PENDING — Push local main branch & paste GitHub URL]`
- **Final Research Report:** [docs/HindiASR_Final_Report.pdf](docs/HindiASR_Final_Report.pdf) | [docs/HindiASR_Final_Report.docx](docs/HindiASR_Final_Report.docx) (editable)

## Headline Verified Results

### A. Held-Out FLEURS Hindi Test (`N = 418`, Pure FP16 — Frozen Epoch 3 `5a75ef383ddc2122`)

| Metric | Zero-Shot Baseline | LoRA Epoch 3 | Absolute Δ | Rel. Reduction | Paired Bootstrap 95% CI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Normalized WER (Primary)** | 66.4246% | **47.9857%** | **−18.4389 pp** | **−27.76%** | **`[14.64, 22.87]` pp** |
| **Normalized CER (Primary)** | 33.7854% | **27.1353%** | **−6.6501 pp** | **−19.68%** | **`[3.42, 10.23]` pp** |
| Raw WER (Secondary) | 71.2837% | 52.3898% | −18.8939 pp | −26.51% | — |
| Raw CER (Secondary) | 34.7811% | 28.2966% | −6.4845 pp | −18.64% | — |
| Short-Form Norm WER (`N = 417`) | 66.0653% | 47.8498% | −18.2155 pp | −27.57% | JiWER `all_match=True` |
| Long-Form Norm WER (`N = 1`, 30 s chunks) | 118.31% | 67.61% | −50.70 pp | −42.85% | Included in `N = 418` |

- Repetition loops: **`32 → 2`** (−93.8%) | Near-truncation: **`57 → 30`** (−47.4%) | **Latin script presence: `7 → 241`** (e.g., validation tokens `absolvi`, `prend`, `absolute`).
- Inference time (`N = 418`): Baseline **`146.7741 s`** | Unmerged LoRA **`200.292 s`**.

### B. Real-World Hindi Audio Demo (`4` Clips, `20.757 s`, Provisional References)

| Clip | Scenario | Baseline Norm WER | LoRA Ep 3 Norm WER | Outcome |
| :--- | :--- | :---: | :---: | :--- |
| `clip1_clean.wav` | Clean Hindi | 50.00% | **16.67%** | Improved (−33.33 pp) |
| `clip2_conversation.wav` | Conversation | 33.33% | **22.22%** | Improved (−11.11 pp) |
| `clip3_mixed.wav` | Mixed Hindi-English | **36.36%** | **100.00%** | Collapsed (`"absolve."`) |
| `clip4_noise.wav` | Background noise | 45.45% | **36.36%** | Improved (−9.09 pp) |
| **Aggregate (`N = 4`)** | **20.757 s total** | **40.5405%** | **48.6486%** | **+8.11 pp (worse)** |

- Aggregate CER: **`14.3713% → 47.9042%`** | Raw WER: **`51.3514% → 59.4595%`** | Raw CER: **`17.3410% → 49.1329%`** | Time: `1.879 s` vs `2.130 s`.
- Unwanted cross-lingual tokens observed: **`absolute`**, **`absolve`**, and Cyrillic **`еся`**.
- **Important distinction:** In-domain FLEURS read-speech WER improved **27.76% relative**, while the 4-clip real-world aggregate degraded solely because one out-of-distribution code-mixed clip collapsed to `"absolve."` (3 of 4 clips improved). References remain provisional until independently verified. Raw audio excluded from Git/ZIP.
- Consolidated Kaggle artifact: `HindiASR_essential_artifacts.zip` (`32` files, `14.80 MiB`, SHA-256 prefix **`b79d26b162fd3c61`**).

## Repository Structure

```text
HindiASR/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── HindiASR_Finetuning.ipynb     # End-to-end Kaggle notebook (Phases 1–5 + recovery + results)
├── src/                              # Modular normalization, audio, audit, metrics, eval & LoRA helpers
├── tests/                            # 42 CPU-compatible stdlib unit tests (no GPU/HF install required)
└── docs/
    ├── HindiASR_Final_Report.pdf     # Single submission research report (PDF)
    ├── HindiASR_Final_Report.docx    # Editable submission report (DOCX)
    ├── assets/                       # 5 verified 200-DPI charts generated from actual results
    ├── PHASE_0_REPORT.md … PHASE_5_REPORT.md
    ├── PHASE_5_DEMO_SCRIPT.md        # Exact 3–5 min video script & recording checklist
    ├── RESEARCH.md
    ├── EXPERIMENTAL_PROTOCOL.md
    └── IMPLEMENTATION_PLAN.md
```

## Quick Reproducibility

1. **Local CPU unit tests (zero ML installs):** `py -3.12 -m unittest discover -s tests -v` → **42 / 42 PASSED**.
2. **Kaggle Free GPU (`T4 x2`, Internet On):** Import [notebooks/HindiASR_Finetuning.ipynb](notebooks/HindiASR_Finetuning.ipynb) (`openai/whisper-small @ 973afd24965f72e36ca33b3055d56a652f456b4d`, `google/fleurs` `hi_in` `@ d5f215a493cfee7cb1c6cf53fca907904cd02f61`).
3. **Licenses:** Google FLEURS — **CC-BY-4.0** | OpenAI Whisper Small — **Apache-2.0** (HF card) / **MIT** (OpenAI repo).
