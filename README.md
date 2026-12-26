# HindiASR

Reproducible, resource-constrained fine-tuning and evaluation of open-source Automatic Speech Recognition (ASR) for Hindi speech, developed as a technical hiring assignment for **MySivi AI**.

## Public Links

> **Status:** Phase 0 complete — links will be populated upon completion of Phase 3 (Dec 27, 2026).

- **Executable Notebook (Kaggle / Colab):** _TBD (Phase 1–3)_
- **Real-Audio Demonstration Video:** _TBD (Phase 3)_

## Project Status

- **Current Phase:** Phase 5 — Real-World Hindi Audio Demonstration & Video (**Code ready; awaiting recorded demo clips & public links**)
- **Final Held-Out Test (`N = 418`, Pure FP16, Frozen Epoch 3 `5a75ef383ddc2122`):** Norm WER **`66.42%` → `47.99%`** (-18.44 pp, **-27.76% rel.**, 95% CI `[14.64, 22.87]` pp) | Norm CER **`33.79%` → `27.14%`** (-6.65 pp, **-19.68% rel.**, 95% CI `[3.42, 10.23]` pp) | Raw WER `71.28%` → `52.39%` | Raw CER `34.78%` → `28.30%` | JiWER `all_match=True` | Short-form `N=417`: `66.07%` → `47.85%` | Long-form `N=1`: `118.31%` → `67.61%`.
- **Diagnostics & Honest Limitation:** Repetition loops **`32 → 2`**, near-truncation **`57 → 30`**, **but** Latin script artifact presence rose **`7 → 241`** (e.g., validation tokens `absolvi`, `prend`, `absolute`); documented candidly without post-hoc test tuning.
- **Budget:** ₹0 (free-tier compute only)
- **Target Completion:** December 27, 2026 (3-day timeline)
- **Primary Evaluation Focus:** Research rigor, controlled experimental methodology, Hindi Unicode hygiene, and measurable WER/CER improvement over a zero-shot baseline on an untouched test set.

## Selected Approach (Phase 0 Decision)

| Component | Selection | Rationale |
| :--- | :--- | :--- |
| **Base Model** | `openai/whisper-small` (~244M, Apache-2.0 on HF card / MIT on OpenAI repo) | Zero-shot Hindi baseline (43.6% FLEURS WER reported in arXiv:2212.04356) with enough headroom for measurable gain and fast T4 fine-tuning. |
| **Fine-Tuning Method** | LoRA (FP16, `q_proj` & `v_proj`) | Low overfitting risk on small training data, ~1–2% trainable parameters, compact adapters, fast convergence, and easy reproducibility without NF4 quantization overhead. |
| **Primary Dataset** | `google/fleurs` (`hi_in`, CC-BY-4.0) | Non-gated, 1.86 GiB (2.00 GB) Parquet (`revision="refs/convert/parquet"`), 16 kHz, official `train`/`validation`/`test` splits (2,120 / 239 / 418 rows). Paper documents speaker-disjoint splits; HF Parquet omits `speaker_id`. |
| **Secondary Data Option** | `ai4bharat/Kathbath` (`hindi`, CC-BY-4.0, auto-gated) or OpenSLR 103 (MUCS Hindi) | Fallback augmentation pool only if FLEURS-only training underfits or shows insufficient improvement (requires HF terms acceptance for Kathbath). |
| **Training Environment** | Kaggle Notebooks Free GPU (`T4 x2`, ~30 h/wk, 12 h session) | Predictable weekly quota and background execution (`Save & Run All`); Google Colab free single T4 as fallback. |
| **Local Development** | Windows 11, Git 2.53.0, Python 3.14.3, 15.71 GB RAM, RTX 2050 (4 GB VRAM) | Used strictly for planning, documentation, code authoring, and Git control; training runs on Kaggle/Colab Linux GPUs. |

## Documentation Index

- [docs/RESEARCH.md](docs/RESEARCH.md) — Hardware audit, model/dataset comparisons, fine-tuning strategy, compute feasibility, and authoritative sources.
- [docs/EXPERIMENTAL_PROTOCOL.md](docs/EXPERIMENTAL_PROTOCOL.md) — Controlled protocol, splits, leakage checks, Devanagari normalization, decoding settings, metrics, error analysis, and threats to validity.
- [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) — Initial hyperparameters, fallback configs, checkpoint recovery, risk register, and 3-day execution schedule.
- [docs/PHASE_0_REPORT.md](docs/PHASE_0_REPORT.md) — Concise sign-off summary addressing all 10 Phase 0 acceptance criteria (updated with Phase 1 corrections).
- [docs/PHASE_1_REPORT.md](docs/PHASE_1_REPORT.md) — Phase 1 dataset verification, normalization/auditing implementation, and actual Kaggle audit results.
- [docs/PHASE_2_REPORT.md](docs/PHASE_2_REPORT.md) — Zero-shot baseline evaluation implementation and measured validation metrics.
- [docs/PHASE_3_REPORT.md](docs/PHASE_3_REPORT.md) — LoRA fine-tuning, diagnostics, smoke test, training curve results, and pure-FP16 Epoch 3 verification.
- [docs/PHASE_4_REPORT.md](docs/PHASE_4_REPORT.md) — Final held-out test evaluation (418 & 417), paired bootstrap 95% CIs, and Latin artifact limitation.
- [docs/PHASE_5_DEMO_SCRIPT.md](docs/PHASE_5_DEMO_SCRIPT.md) — Concise 2–3 minute real-audio demo video script and Kaggle recording guide.

## Repository Structure

- `src/` — Deterministic Hindi normalization, audio decoding/preprocessing, dataset auditing, and WER/CER metric helpers.
- `tests/` — Lightweight CPU-compatible unit tests (`unittest` / `pytest`).
- `notebooks/HindiASR_Finetuning.ipynb` — Self-contained Kaggle notebook for Phase 1 verification, auditing, preprocessing, and visualization.
- `requirements.txt` — Pinned HF/ASR dependencies (excludes `torch`/`torchaudio` to preserve Kaggle's CUDA build).
