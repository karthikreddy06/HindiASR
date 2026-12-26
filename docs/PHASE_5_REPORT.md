# Phase 5 Report — Real-World Hindi Audio Demonstration (Actual Measured Results)

**Project:** HindiASR (MySivi AI Technical Hiring Assignment)
**Date:** December 26, 2026
**Status:** Kaggle Phase 5 execution **COMPLETE** (raw user voice audio excluded from Git/ZIP).

---

## 1. Per-Clip & Aggregate Measured Results (`4` Clips, `20.757 s`, Pure FP16)

> **Reference Status:** Provisional until independently verified against recordings. Frozen Epoch 3 adapter SHA-256 prefix: **`5a75ef383ddc2122`**.

| Clip | Scenario | Provisional Reference | Baseline Norm WER | LoRA Ep 3 Norm WER | Observation |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `clip1_clean.wav` | Clean Hindi | आज का मौसम बहुत अच्छा है। | 50.00% | **16.67%** | Improved (−33.33 pp) |
| `clip2_conversation.wav` | Conversational | आप कैसे हैं? क्या हम कल मिल सकते हैं? | 33.33% | **22.22%** | Improved (−11.11 pp) |
| `clip3_mixed.wav` | Mixed Hindi-English | आज मेरी ऑनलाइन मीटिंग है और मुझे प्रोजेक्ट पूरा करना है। | **36.36%** | **100.00%** | **Collapsed** (emitted only `"absolve."`) |
| `clip4_noise.wav` | Background noise | मुझे रेलवे स्टेशन जाना है। क्या आप रास्ता बता सकते हैं? | 45.45% | **36.36%** | Improved (−9.09 pp) |

### Aggregate Demo Metrics (`N = 4`, `20.757 s`)

| Metric | Zero-Shot Baseline | LoRA Epoch 3 | Δ (pp) |
| :--- | :---: | :---: | :---: |
| **Normalized WER** | 40.5405% | **48.6486%** | **+8.1081 pp (worse)** |
| **Normalized CER** | 14.3713% | **47.9042%** | **+33.5329 pp (worse)** |
| Raw WER | 51.3514% | 59.4595% | +8.1081 pp (worse) |
| Raw CER | 17.3410% | 49.1329% | +31.7919 pp (worse) |

- **Inference wall time:** Baseline **`1.879 s`** | Fine-tuned **`2.130 s`**.
- **Unwanted cross-lingual tokens observed:** **`absolute`**, **`absolve`**, and Cyrillic **`еся`**.
- **Consolidated Kaggle artifact:** `/kaggle/working/HindiASR_essential_artifacts.zip` — `32` files, `14.80 MiB`, SHA-256 prefix **`b79d26b162fd3c61`** (raw audio excluded).

## 2. Distinguishing Held-Out Test Gain vs. Real-World Demo Regression

- **In-domain held-out FLEURS test (`N = 418`, read Hindi):** **−27.76% relative WER** (`66.4246% → 47.9857%`, 95% CI `[14.64, 22.87]` pp), **−19.68% relative CER**, repetition loops **`32 → 2`**.
- **Small out-of-domain real-audio demo (`N = 4`, `20.757 s`):** **3 of 4 clips improved**, but **1 catastrophic hallucination** on the code-mixed clip (`clip3_mixed.wav` → `"absolve."`, 100% WER) reversed the 4-clip aggregate WER (`40.54% → 48.65%`) and CER (`14.37% → 47.90%`).

## 3. Hypotheses for Failure Modes _(Unconfirmed — Not Established Facts)_

1. **Multilingual token / subword hallucination:** Adapting Whisper's shared multilingual decoder on only ~6.66 h of monolingual read Hindi may have perturbed rare output logit regions, elevating English/Latin/Cyrillic tokens (`absolve`, `absolute`, `absolvi`, `prend`, Cyrillic `еся`) — consistent with the `7 → 241` Latin-presence increase on the held-out test set.
2. **Decoder conditioning & prompt/EOS sensitivity:** Subtle shifts in how `<|startoftranscript|><|hi|><|transcribe|><|notimestamps|>` and `<|endoftext|>` interact under teacher forcing vs. free-running greedy decoding may trigger premature collapse on out-of-distribution inputs.
3. **Label construction & target tokenization:** Requires a dedicated audit of training target token IDs (non-Devanagari characters, special tokens, BOS/EOS alignment, and normalization edge cases).
4. **Domain shift & code-mixing scarcity:** FLEURS `hi_in` contains clean encyclopedic read Hindi; English loanwords and conversational code-switching (`ऑनलाइन मीटिंग`, `प्रोजेक्ट`) are severely underrepresented.
5. **High small-sample variance & provisional references:** With only 4 clips (20.757 s), one collapsed clip dominates aggregate CER/WER; spoken transcripts must also be independently verified against the provisional references.

## 4. Recommended Future Engineering Work

1. **Decoder conditioning audit:** Inspect prompt token IDs, `forced_decoder_ids`, EOS probabilities, and greedy vs. beam decoding strictly on validation.
2. **Multilingual token hallucination analysis:** Log top unexpected Latin/Cyrillic token IDs, output logit entropy, and step-by-step distributions on validation (never tuning on test).
3. **Label construction audit:** Verify every training target sequence for stray scripts, truncation, whitespace, and exact BOS/EOS/mask alignment.
4. **Diverse Hindi & Hinglish training data:** Scale beyond 6.66 h using AI4Bharat Kathbath (~150 h), IndicVoices, and code-switched corpora (e.g., MUCS 103).
5. **Deployment optimization:** Merge LoRA weights (`merge_and_unload()`) to remove the unmerged inference latency overhead (`1.879 s → 2.130 s` on demo; `146.8 s → 200.3 s` on test).
