# Experimental Protocol — HindiASR

This document defines the controlled, leakage-free experimental protocol to evaluate zero-shot vs. fine-tuned Hindi ASR on `openai/whisper-small`. All design decisions prioritize scientific validity and reproducibility over leaderboard chasing.

---

## 1. Research Question and Hypothesis

- **Question:** Does parameter-efficient LoRA fine-tuning of `openai/whisper-small` on `google/fleurs` (`hi_in`) produce a statistically meaningful and qualitatively verifiable reduction in Hindi WER and CER on an untouched, speaker-disjoint test set compared to the zero-shot baseline under identical decoding and normalization settings?
- **Primary Evaluation Rule:** No hyperparameter, stopping step, LoRA rank, learning rate, prompt, or post-processing rule may ever be chosen using test-set metrics.

---

## 2. Reproducibility Controls

| Control | Specification |
| :--- | :--- |
| Global Random Seed | `SEED = 42` applied to Python `random`, `numpy.random`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, and `transformers.set_seed(42)`. |
| Determinism Flags | Set `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False` (log any nondeterministic ops if PyTorch warns). |
| Environment Logging | Record exact `python`, `torch`, `transformers`, `peft`, `datasets`, `accelerate`, `jiwer`, `soundfile`, `librosa` versions, CUDA version, and GPU name (`nvidia-smi`) at notebook start. |
| Dataset Revision Pinning | Load `google/fleurs` (`hi_in`) with explicit `revision="d5f215a493cfee7cb1c6cf53fca907904cd02f61"` (the verified `refs/convert/parquet` commit SHA; fallback `refs/convert/parquet`). |
| Model Revision Pinning | Pin/log `openai/whisper-small` HF commit SHA (`973afd24965f72e36ca33b3055d56a652f456b4d`). |
| Config Snapshot | Persist all hyperparameters, decoding args, and normalization settings in a JSON manifest saved alongside each adapter checkpoint. |

---

## 3. Data Splits and Leakage Checks

### 3.1 Split Allocation

Use the official `google/fleurs` (`hi_in`) splits (arXiv:2205.12446; exact live counts re-verified in Phase 1):

- **Train:** `train` (2,120 rows; **6.66 h measured on Kaggle**; 2,115 ≤30 s, 5 >30 s) — model weight updates only.
- **Validation:** `validation` (239 rows; **0.71 h measured on Kaggle**; all 239 ≤30 s) — zero-shot baseline, checkpoint selection, early stopping, and hyperparameter/ablation comparisons.
- **Test (Untouched):** `test` (418 rows; **1.34 h measured on Kaggle**; 417 ≤30 s, 1 >30 s) — automated integrity checks completed in Phase 1; reserved strictly for single final evaluation.

### 3.3 Proposed Final Test Evaluation Protocol (To Be Finalized Before Test Inference)

1. **Primary Official Test Set (All 418 Samples):** Evaluate both the zero-shot baseline (`openai/whisper-small`) and the winning validation-selected checkpoint across **all 418 official test recordings** using identical decoding settings. For the **single test recording exceeding 30 s**, use identical Whisper long-form decoding (`return_timestamps=False` chunked/sequential sliding window or identical Transformers long-form pipeline config, locked identically across both models *before* running test inference).
2. **Secondary Short-Form Comparison (417 Samples ≤30 s):** Report corpus-level raw & normalized WER/CER separately on the 417 short-form test samples to match the single-window 30 s inference regime cleanly without confounding chunk-boundary effects.
3. **Integrity Rule:** No test transcripts are manually inspected, and neither the 418- nor 417-sample test results may ever be used for checkpoint selection, decoding tuning, or hyperparameter changes.

### 3.2 Mandatory Data Hygiene Checks (Phase 1, before training)

Run and log explicit assertions/reports for:
1. **Speaker Disjointness (Conditional):** Check `speaker_id` overlap **only if** a speaker identifier column exists in the loaded schema. For `google/fleurs` (`hi_in`) Parquet, HF metadata verified **no `speaker_id` column is present** (only `gender`, which is not a speaker ID). Record speaker disjointness as *documented in arXiv:2205.12446 but not programmatically verifiable from Parquet metadata*.
2. **Transcript Overlap:** Check exact and normalized `transcription` / `raw_transcription` intersections across splits.
3. **Duplicate Audio Check:** Compute SHA-256 hashes over **canonical decoded waveforms** (`float32`, mono, 16 kHz, contiguous byte representation) — not solely container bytes — to catch identical audio encoded with differing headers. Report within-split and cross-split matches; never silently drop rows.
4. **Audio & Label Quality:** Check for null/empty transcripts, non-finite waveform samples (`NaN`/`Inf`), zero-amplitude clips, sampling rate mismatches (confirm 16,000 Hz mono), and durations > 30.0 s (Whisper encoder window limit) or < 0.3 s.
5. **Token Length Audit:** Verify tokenized target label lengths fit Whisper's `max_target_positions = 448`. Log distribution (mean, p95, max).

---

## 4. Audio Preprocessing and Tokenization

- Resample audio to **16,000 Hz, mono, float32** if not already 16 kHz.
- Compute 80-bin log-Mel spectrograms via `WhisperFeatureExtractor.from_pretrained("openai/whisper-small")` (padding/truncating to 30 s per Whisper convention).
- Tokenize transcripts using `WhisperTokenizer.from_pretrained("openai/whisper-small", language="hi", task="transcribe")`.
- Use the dataset's `transcription` vs `raw_transcription` field **consistently** across train, val, and test (document exact choice in Phase 1 after inspecting sample pairs; typically `raw_transcription` preserves proper Devanagari casing/punctuation and standard orthography, while `transcription` is lowercased/cleaned — choose **one** source column and report both raw and normalized metrics).
- **Training Target Normalization:** Apply only *lossless canonical Unicode normalization* (NFC + strip invisible ZWJ/ZWNJ/ZWSP/BOM + collapse whitespace + trim) to training labels so the model learns consistent Devanagari codepoint ordering without erasing matras, nuktas, or meaningful punctuation.

---

## 5. Hindi Unicode Normalization Specification

Devanagari text can appear visually identical while differing in underlying Unicode code points, which artificially inflates WER and CER. Therefore, we always report **both Raw and Normalized metrics** side by side.

### 5.1 Metric Tiers

1. **Raw (Unnormalized except whitespace trim):** Direct comparison between `reference.strip()` and `hypothesis.strip()` (measures end-to-end string fidelity including punctuation and codepoints).
2. **Primary Normalized (Lossless Devanagari Hygiene):** Applied identically to both reference and hypothesis before computing primary WER and CER:
   1. Unicode **NFC** normalization (`unicodedata.normalize("NFC", text)`).
   2. Strip invisible formatting/control characters: `ZWSP` (`\u200b`), `ZWNJ` (`\u200c`), `ZWJ` (`\u200d`), `BOM` (`\ufeff`), soft hyphen (`\u00ad`).
   3. Normalize danda variants: replace ASCII pipe `|` → `।` (`\u0964`) and `||` → `॥` (`\u0965`).
   4. Normalize common Devanagari/ASCII punctuation spacing; strip standard sentence punctuation (`।`, `॥`, `.`, `,`, `?`, `!`, `:`, `;`, `"`, `'`, `(`, `)`, `-`, `—`, `–`, `…`) for the normalized ASR scoring tier (while keeping it in the Raw tier).
   5. Convert Devanagari digits (`०–९`, `\u0966–\u096f`) to ASCII digits (`0–9`) consistently so numeral script differences do not distort acoustic error measurement.
   6. Collapse consecutive whitespace to a single space and `.strip()`.
   7. **Strict Preservation Rule:** Explicitly **PRESERVE** all Devanagari consonants, independent vowels, vowel **matras** (`ा ि ी ु ू ृ े ै ो ौ`), **halant/virama** (`्`, `\u094d`), **anusvara** (`ं`, `\u0902`), **chandrabindu** (`ँ`, `\u0901`), **visarga** (`ः`, `\u0903`), and **nukta** (`़`, `\u093c` and precomposed nukta letters such as `क़ ख़ ग़ ज़ ड़ ढ़ फ़ य़`).
   - *Rationale:* Preserving nukta, chandrabindu, halant, and matras maintains semantic and phonological distinctions (e.g., `राज` *rāj* "rule" vs. `राज़` *rāz* "secret"; `मैं` vs. `में`).
3. **Diagnostic Folded Tier (Optional Secondary Only):** To quantify purely orthographic/typing conventions separately, we may *additionally* report a secondary diagnostic WER/CER that folds nukta (`क़→क`, `ज़→ज`, etc.) and chandrabindu→anusvara (`ँ→ं`). This diagnostic metric is **never** used for checkpoint selection or headline claims.

---

## 6. Identical Decoding Configuration

Baseline (`openai/whisper-small`) and fine-tuned checkpoints **must** use byte-identical generation parameters:

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| `language` | `"hi"` | Prevents cross-script Urdu/English drift |
| `task` | `"transcribe"` | Prevents accidental `translate` (Hindi→English) |
| `forced_decoder_ids` | Set `model.config.forced_decoder_ids = None` and `model.generation_config.forced_decoder_ids = None`; pass `language="hi"`, `task="transcribe"` via `generation_config` / `generate()` | Avoids Hugging Face conflict warnings/errors in Transformers 4.44+/5.x |
| `do_sample` | `False` | Deterministic decoding |
| `num_beams` | `1` (greedy) | Fast, reproducible primary comparison |
| `max_new_tokens` | `225` | Prevents runaway repetition loops while fitting FLEURS sentences |
| `temperature` | `0.0` | Deterministic |
| `suppress_tokens` / `begin_suppress_tokens` | Default `generation_config` | Unmodified across runs |

*(Optional validation-only ablation: compare `num_beams=1` vs `num_beams=4` after selecting the checkpoint. If beam search is evaluated on test, both baseline and fine-tuned must be evaluated with the same `num_beams=4` setting.)*

---

## 7. Quantitative Evaluation Metrics

Compute with `jiwer` (and cross-check via simple Levenshtein sanity test on synthetic Hindi strings including combining matras):

- **WER (Raw & Primary Normalized):** $\text{WER} = \frac{S + D + I}{N_{\text{words}}} \times 100\%$
- **CER (Raw & Primary Normalized):** $\text{CER} = \frac{S_c + D_c + I_c}{N_{\text{chars}}} \times 100\%$ (computed over Unicode NFC code points excluding spaces only if standard — explicitly document whether spaces are included or excluded; default `jiwer.cer` includes spaces, report consistently across baseline and fine-tuned).
- **Absolute Error Reduction:** $\Delta E = E_{\text{baseline}} - E_{\text{fine-tuned}}$ (percentage points; positive = improvement).
- **Relative Error Reduction (RERR):** $\text{RERR} = \frac{E_{\text{baseline}} - E_{\text{fine-tuned}}}{E_{\text{baseline}}} \times 100\%$.
- **Uncertainty Check:** Compute paired bootstrap 95% confidence interval (1,000 resamples over test utterances) on $\Delta \text{WER}$ and $\Delta \text{CER}$ so small improvements are distinguished from sampling noise given $N_{\text{test}} \approx 418$.
- **Exact Error Counts:** Log corpus-level Substitutions ($S$), Deletions ($D$), Insertions ($I$), Hits ($H$), and Reference totals.

---

## 8. Validation-Based Checkpoint Selection

- Evaluate on `validation` every epoch (or half-epoch / ~65–133 steps depending on final train config).
- **Primary Selection Criterion:** Lowest **Primary Normalized Validation WER**.
- **Tie-Breaker:** Lowest Primary Normalized Validation CER, then lowest validation loss.
- Save best checkpoint adapter + manifest. Log the full training loss, val loss, val WER, and val CER curve across epochs.
- Run **test-set inference only after** training, ablations, and checkpoint selection are frozen.

---

## 9. Qualitative Error Analysis

On the untouched test set (and separately on the real-audio demo clips), inspect a stratified sample (e.g., 20–30 utterances spanning largest improvements, unchanged, and worst regressions) and categorize errors:

1. **Matra / Vowel Sign Errors** (e.g., `ि` vs `ी`, `ु` vs `ू`, missing/extra matra)
2. **Nasalization & Nukta Errors** (`ं` vs `ँ`, `ज़` vs `ज`, `फ़` vs `फ`)
3. **Conjunct / Halant (`्`) & Spelling Errors**
4. **English Loanwords / Proper Nouns / Transliteration** (Devanagari vs Latin script mismatch)
5. **Numerals & Punctuation** (digits vs Hindi number words, danda mismatch)
6. **Acoustic / Truncation / Deletion / Hallucination Loops** (repetitions, cut-off endings)
7. **Slice Diagnostics:** Aggregate normalized WER/CER by speaker `gender` (if present in FLEURS metadata) and utterance duration bucket (`<5s`, `5–10s`, `>10s`).

---

## 10. Independent Real-Audio Demonstration Protocol

- Collect **3–5 short independent Hindi audio clips** (5–15 s each, NOT from FLEURS/Kathbath/Common Voice):
  - Clean native/clear read speech (control)
  - Conversational/spontaneous sentence
  - Utterance with common English loanwords (code-mixed Hindi-English, realistic for MySivi AI)
  - Mild ambient noise / real microphone recording
- Resample/save as 16 kHz mono WAV; record speaker consent and exact ground-truth Devanagari transcript.
- Run **identical** baseline and fine-tuned inference and display verbatim audio, reference, baseline hypothesis, fine-tuned hypothesis, and brief honest commentary (including errors/regressions — no cherry-picking).
- Publish a short screen-recorded demo video (publicly accessible link, e.g., unlisted/public YouTube or Google Drive "Anyone with link") and place it at the top of `README.md` and the final report.

---

## 11. Limitations and Threats to Validity

1. **Domain Scope (Read vs. Spontaneous Speech):** FLEURS is clean, read encyclopedic text (FLoRes-101). Improvements may not transfer linearly to noisy telephony, regional dialects, fast spontaneous speech, or heavy Hinglish code-switching.
2. **Small Training Set:** ~3.5 h of Hindi training speech (~2,120 clips) limits vocabulary coverage and increases run-to-run variance.
3. **Single-Seed Budget Constraint:** A 3-day ₹0 budget typically allows 1 primary seed + limited ablations (not multi-seed ensembles); mitigated by paired bootstrap CIs on test errors.
4. **Evaluation Sensitivity:** Normalizer choices (punct/digits/nukta) strongly affect absolute WER/CER; mitigated by publishing Raw, Primary Normalized, and optional Diagnostic metrics side by side.
5. **Model Capacity Ceiling:** `whisper-small` (~244M) has smaller Hindi representations than `whisper-large-v3` or IndicConformer-600M; this assignment optimizes rigor and measurable delta under free compute, not global SOTA.
6. **Fine-Tuning Leakage vs. Pretraining Contamination:** Automated split audits protect against **fine-tuning data leakage** (`train` vs. `validation`/`test`). They **cannot** detect whether public Wikipedia/FLoRes text appeared in OpenAI Whisper's closed 680,000 h web pretraining corpus — a distinct, unmeasurable threat to absolute zero-shot estimates (though relative fine-tuning gains on disjoint splits remain controlled).
