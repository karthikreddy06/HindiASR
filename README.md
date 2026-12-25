# HindiASR

Reproducible, resource-constrained fine-tuning and evaluation of open-source Automatic Speech Recognition (ASR) for Hindi speech, developed as a technical hiring assignment for **MySivi AI**.

## Public Links

> **Status:** Phase 0 complete — links will be populated upon completion of Phase 3 (Dec 27, 2026).

- **Executable Notebook (Kaggle / Colab):** _TBD (Phase 1–3)_
- **Real-Audio Demonstration Video:** _TBD (Phase 3)_

## Project Status

- **Current Phase:** Phase 0 — Research and Feasibility Analysis (**Complete — awaiting approval to begin Phase 1**)
- **Budget:** ₹0 (free-tier compute only)
- **Target Completion:** December 27, 2026 (3-day timeline)
- **Primary Evaluation Focus:** Research rigor, controlled experimental methodology, Hindi Unicode hygiene, and measurable WER/CER improvement over a zero-shot baseline on an untouched test set.

## Selected Approach (Phase 0 Decision)

| Component | Selection | Rationale |
| :--- | :--- | :--- |
| **Base Model** | `openai/whisper-small` (~244M, MIT) | Strong zero-shot Hindi starting point (43.6% FLEURS WER reported in arXiv:2212.04356) with enough headroom for measurable gain and fast T4 fine-tuning. |
| **Fine-Tuning Method** | LoRA (FP16, `q_proj` & `v_proj`) | Low overfitting risk on small training data, ~1–2% trainable parameters, compact adapters, fast convergence, and easy reproducibility without NF4 quantization overhead. |
| **Primary Dataset** | `google/fleurs` (`hi_in`, CC-BY-4.0) | Non-gated, ~2 GB Parquet (`revision="refs/convert/parquet"`), 16 kHz, speaker-disjoint official `train` / `validation` / `test` splits. |
| **Secondary Data Option** | `ai4bharat/Kathbath` (`hindi`, CC-BY-4.0, auto-gated) or OpenSLR 103 (MUCS Hindi) | Fallback augmentation pool only if FLEURS-only training underfits or shows insufficient improvement (requires HF terms acceptance for Kathbath). |
| **Training Environment** | Kaggle Notebooks Free GPU (`T4 x2`, ~30 h/wk, 12 h session) | Predictable weekly quota and background execution (`Save & Run All`); Google Colab free single T4 as fallback. |
| **Local Development** | Windows 11, Git 2.53.0, Python 3.14.3, 15.71 GB RAM, RTX 2050 (4 GB VRAM) | Used strictly for planning, documentation, code authoring, and Git control; training runs on Kaggle/Colab Linux GPUs. |

## Documentation Index

- [docs/RESEARCH.md](docs/RESEARCH.md) — Hardware audit, model/dataset comparisons, fine-tuning strategy, compute feasibility, and authoritative sources.
- [docs/EXPERIMENTAL_PROTOCOL.md](docs/EXPERIMENTAL_PROTOCOL.md) — Controlled protocol, splits, leakage checks, Devanagari normalization, decoding settings, metrics, error analysis, and threats to validity.
- [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) — Initial hyperparameters, fallback configs, checkpoint recovery, risk register, and 3-day execution schedule.
- [docs/PHASE_0_REPORT.md](docs/PHASE_0_REPORT.md) — Concise sign-off summary addressing all 10 Phase 0 acceptance criteria.

## Repository Scope (Phase 0)

Only Phase 0 documentation exists at this stage. No model weights, datasets, training code, or Python dependencies have been downloaded or installed.
