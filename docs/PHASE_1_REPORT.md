# Phase 1 Report — Environment, Dataset Audit Pipeline & Kaggle Notebook

**Project:** HindiASR (MySivi AI Technical Hiring Assignment)
**Date:** December 25, 2026
**Budget:** ₹0 | **Seed:** `42`
**Status:** Kaggle runtime validation **COMPLETE** (Dec 25, 2026) — synchronized loader fix applied; proceeding to Phase 2 zero-shot baseline evaluation.

---

## 1. Phase 0 Corrections Applied

All Phase 0 documentation has been updated with verified facts:

1. **Model license (`openai/whisper-small`):** Live HF Hub API returned `license: apache-2.0` (SHA `973afd24965f72e36ca33b3055d56a652f456b4d`, `gated: false`); OpenAI's upstream GitHub repository uses MIT. Both are now stated accurately across `README.md`, `docs/RESEARCH.md`, `docs/IMPLEMENTATION_PLAN.md`, and `docs/PHASE_0_REPORT.md`.
2. **Dataset speaker metadata (`google/fleurs`, `hi_in`):** Live HF `datasets-server` schema confirmed **no `speaker_id` column** exists in the Parquet files (`gender` is present, not a speaker ID). Speaker-disjointness is documented in *arXiv:2205.12446* and **cannot** be asserted programmatically from HF Parquet metadata alone.
3. **Whisper paper benchmark precision (`arXiv:2212.04356`):** Small (`43.6%`), Medium (`31.5%`), and Large (`25.0%`) verified via search summaries; `large-v2` corrected from `21.5%` to `21.9%`. Tiny (`~102.3%`) and Base (`~106.5%`) flagged as secondary summary figures pending direct PDF Table 11 check.
4. **Fine-tuning leakage vs. pretraining contamination:** Explicitly separated in `docs/RESEARCH.md` and `docs/EXPERIMENTAL_PROTOCOL.md`.
5. **Estimates vs. measurements:** Audio durations (`~3.5 h / ~0.4 h / ~0.7 h`), GPU VRAM (`~5–8 GB`), and training duration (`~40–70 min`) remain labeled **[Estimate]** until measured on Kaggle.
6. **`forced_decoder_ids` handling:** Protocol updated to clear `forced_decoder_ids = None` on both model and generation config and pass `language="hi"`, `task="transcribe"` cleanly (prevents Transformers 4.44+/5.x conflict errors).

---

## 2. Verified Dataset Accessibility & Metadata (Live HF API — Zero Bulk Download)

Queried read-only from Hugging Face Hub API and `datasets-server` on December 25, 2026:

| Field | Verified Value |
| :--- | :--- |
| Dataset ID / Config | `google/fleurs` / `hi_in` |
| Gated / Disabled | `gated: false`, `disabled: false` |
| License | `cc-by-4.0` (attribution required in report/notebook) |
| `main` Commit SHA | `70bb2e84b976b7e960aa89f1c648e09c59f894dd` |
| Pinned Parquet Revision (`refs/convert/parquet`) | **`d5f215a493cfee7cb1c6cf53fca907904cd02f61`** |
| Model Pinned Revision (`openai/whisper-small`) | **`973afd24965f72e36ca33b3055d56a652f456b4d`** |
| Sampling Rate (schema) | `16000 Hz` |
| Schema (10 columns) | `id`, `num_samples`, `path`, `audio`, `transcription`, `raw_transcription`, `gender` (`male`/`female`/`other`), `lang_id` (102 langs), `language`, `lang_group_id` (7 groups) |
| Split: `train` | **2,120 rows** | `hi_in/train/0000.parquet` = `1,529,543,468` bytes (~1.42 GiB / 1.53 GB) |
| Split: `validation` | **239 rows** | `hi_in/validation/0000.parquet` = `161,992,910` bytes (~154.5 MiB / 162.0 MB) |
| Split: `test` | **418 rows** | `hi_in/test/0000.parquet` = `305,903,369` bytes (~291.7 MiB / 305.9 MB) |
| **Total** | **2,777 rows** | `1,997,439,747` bytes (~1.86 GiB / 2.00 GB) |

*Note:* `datasets-server /first-rows` returned HTTP 501 (not implemented for this dataset), so live audio/transcript sample inspection and exact duration measurement are performed on Kaggle inside `notebooks/HindiASR_Finetuning.ipynb` (Section 5–6).

---

## 3. Environment & Dependency Compatibility

- **Local Python runtimes discovered (no system modifications made):** Python `3.14.3` (default), `3.12.10`, and `3.11.0`. All local Phase 1 unit tests were executed under **Python `3.12.10`** using stdlib only (no ML packages installed locally).
- **Kaggle target (`requirements.txt`):** Preserves Kaggle's preinstalled CUDA-enabled `torch` / `torchaudio` and pins non-PyTorch dependencies:
  - `transformers>=4.45.0,<5.0.0` (avoids v5 breaking API churn)
  - `datasets>=3.2.0,<4.0.0` (avoids `datasets>=4.0` `torchcodec`/FFmpeg breaking change)
  - `peft>=0.13.2,<0.19.0`, `accelerate>=1.0.0,<2.0.0`, `huggingface_hub>=0.25.0,<1.0.0`
  - `soundfile>=0.12.1,<1.0.0`, `librosa>=0.10.2,<1.0.0`, `scipy>=1.11.0`, `numpy>=1.26.0,<3.0.0`, `jiwer>=3.0.4,<4.0.0`
- **Audio decoding strategy:** Cast `audio` to `Audio(decode=False)` and decode raw FLAC/WAV/OGG bytes via `soundfile` — zero `torchcodec`/FFmpeg dependency.

---

## 4. Preprocessing, Normalization & Auditing Implementation

| Module | Purpose |
| :--- | :--- |
| [src/normalization.py](../src/normalization.py) | Deterministic `normalize_for_training` (NFC, strip explicit invisibles `ZWSP/ZWNJ/ZWJ/LRM/RLM/WJ/SHY/BOM`, ASCII pipe danda→`।`/`॥`, collapse whitespace) and `normalize_for_eval` (+ Devanagari→ASCII digits, listed punctuation→space, ASCII-only lowercase). Preserves all Devanagari consonants, vowels, matras, halant, nukta, anusvara, chandrabindu, and visarga. No transliteration, no word deletion, no model dependency. |
| [src/audio.py](../src/audio.py) | `soundfile` byte decoding, mono conversion, resampling (`scipy.signal.resample_poly` / `librosa` fallback), waveform integrity validation (empty, `NaN`/`Inf`, silence, SR mismatch, `<0.3 s`, `>30.0 s`), canonical decoded waveform SHA-256 (`-0.0` normalized to `+0.0`, bound to SR & length), and quantile summaries. |
| [src/dataset_audit.py](../src/dataset_audit.py) | Schema check, within-/cross-split canonical waveform duplicate detection, exact & normalized transcript overlap (canonical `train_vs_validation`, `train_vs_test`, `validation_vs_test` ordering), conditional speaker overlap (`available: False` when `speaker_id` absent), token overflow check (`>448`), and explicit itemized exclusion logging (never silent drops). |
| [src/metrics.py](../src/metrics.py) | Corpus-level Levenshtein WER & CER (CER includes spaces, matching `jiwer.cer`) returning exact S/D/I/H/ref counts, raw & normalized evaluation, and absolute/relative error reduction helpers. Cross-checked against `jiwer` inside the Kaggle notebook. |
| [src/preprocessing.py](../src/preprocessing.py) | Locked `Phase1Config` dataclass, per-example streaming preprocessor, UTF-8 JSONL manifest writer, and JSON report serializer. |

---

## 5. Verification Status: Local vs. Pending Kaggle

### Local CPU Unit Tests (Executed)
- Command: `py -3.12 -m unittest discover -s tests -v`
- Result: **24 / 24 PASSED in 0.212s** (0 failures, 0 errors).
  - `test_normalization.py` (8 tests): empty/None, NFC nukta canonicalization & preservation (`राज` vs `राज़`), matras/halant/anusvara/chandrabindu/visarga (`हँस` vs `हंस`), invisible character stripping, danda/punctuation, digit conversion, mixed Hindi-English, idempotency.
  - `test_audio.py` (5 tests): 1D/2D mono conversion, valid waveform, all failure modes, canonical SHA-256 equivalence/sensitivity, quantiles.
  - `test_dataset_audit.py` (6 tests): schema check, within-/cross-split duplicates, normalized transcript overlap, conditional speaker overlap, full audit/exclusion summary, `process_example` + JSONL write.
  - `test_metrics.py` (5 tests): perfect match, S/D/I + matra CER, mismatched length guard, raw vs normalized delta, error reduction.
- Notebook syntax/cell verification: `notebooks/HindiASR_Finetuning.ipynb` (22 cells, 12 code cells, `nbformat 4.5`) validated via `ast.parse`, `json.load`, and embedded utility cell execution smoke test.

### Actual Kaggle Verification Results (Executed Dec 25, 2026)

- **Environment:** Python `3.13.16` | PyTorch `2.11.0+cu130` | Transformers `4.57.6` | Datasets `3.6.0` | PEFT `0.18.1` | Accelerate `1.15.0` | Hugging Face Hub `0.36.2`
- **Hardware:** `2 × Tesla T4` (`14.56 GiB` VRAM each) | System RAM: `31.35 GiB` | Initial free disk: `19.50 GiB`
- **Loader fix applied:** Direct `load_dataset("google/fleurs", "hi_in", revision=...)` failed with `ValueError: BuilderConfig 'hi_in' not found. Available: ['default']`. Resolved by listing files via `HfApi().list_repo_files()` on the pinned revision, selecting Parquet shards under `hi_in/{train,validation,test}/`, building revision-pinned `hf://datasets/` URLs, loading via `load_dataset("parquet", data_files=...)`, and asserting split counts. Preserves `Audio(decode=False)` and explicit SoundFile decoding.
- **Measured Split Statistics:**
  - `train`: **2,120 samples**, **6.66 hours** (`2,115` short-form ≤30 s; **5 > 30 s**)
  - `validation`: **239 samples**, **0.71 hours** (`239` short-form ≤30 s; **0 > 30 s**)
  - `test`: **418 samples**, **1.34 hours** (`417` short-form ≤30 s; **1 > 30 s**)
  - **Total:** **2,777 samples**, **~8.71 hours** | All recordings **16 kHz**
- **Integrity & Leakage Audit:**
  - Within-split audio duplicates: **0** | Cross-split audio duplicates: **0**
  - Exact & normalized cross-split transcript overlaps: **0**
  - Speaker IDs: **unavailable** (independent speaker-disjointness verification not possible from HF Parquet metadata)
  - Whisper feature shape: **`(1, 80, 3000)` `float32`**
  - All 3 manifests (`train.jsonl`, `validation.jsonl`, `test.jsonl`) and `phase1_audit_report.json` generated
  - **7 automated checks passed**; 1 informational limitation (absent `speaker_id`)
- **Pip/Dependency Notes:** Any unrelated preinstalled Kaggle package resolver warnings did not affect execution or imports; CUDA PyTorch (`2.11.0+cu130`) remained intact.

---

## 6. Exact Instructions to Run Phase 1 on Kaggle

1. Go to [kaggle.com/code](https://www.kaggle.com/code) → **New Notebook** → **File → Import Notebook** → upload `notebooks/HindiASR_Finetuning.ipynb`.
2. Right sidebar **Settings**:
   - **Accelerator:** `GPU T4 x2` (optional for Phase 1 audit, required for Phase 2).
   - **Internet:** **On** (required to download `google/fleurs` Parquet & Whisper tokenizer metadata).
3. Click **Run All** (or **Save Version → Save & Run All**).
4. After completion (~5–12 min estimate), inspect `/kaggle/working/phase1_outputs/`:
   - `phase1_audit_report.json`
   - `phase1_dataset_stats.png`
   - `manifests/train.jsonl`, `manifests/validation.jsonl`, `manifests/test.jsonl`
5. Share the printed **Phase 1 Automated Checklist**, summary table, exact Python/package versions, and GPU info back here before starting Phase 2.

---

## 7. Blockers & Phase 2 Readiness

- **Blockers:** No code blockers. Live Kaggle execution is required to replace estimated audio durations/VRAM and confirm zero cross-split duplicates/overlaps on the actual downloaded Parquet files.
- **Phase 2 Readiness:** **Ready for Kaggle Phase 1 run; NOT yet ready for Phase 2 fine-tuning** until Kaggle audit results are reviewed and approved.
