# Phase 5 — Exact 3–5 Minute Video Recording Script & Instructions

**Target Length:** ~4 min 20 sec (strictly inside 3–5 min) | **Budget:** ₹0 | **Frozen Adapter:** Epoch 3 (`5a75ef383ddc2122`)

> **Privacy Reminder:** Only publish your own voice recordings once you explicitly approve making them public (Unlisted/Public YouTube or Drive *Anyone with link*). Raw voice files are excluded from GitHub and both ZIP archives.

---

## Screen-by-Screen Recording Script (4 min 20 sec)

### Scene 1 — Opening & Problem Context (0:00 – 0:30)
- **On Screen:** `README.md` or Page 1 banner of `docs/HindiASR_Final_Report.pdf`.
- **Say:** *"Hi, I'm [Name]. This is HindiASR, my applied AI research assignment for MySivi AI. My goal was a controlled, reproducible, ₹0-budget study of Hindi Automatic Speech Recognition using `openai/whisper-small` and LoRA on free Kaggle Tesla T4 GPUs — reporting both measurable gains and real-world failure modes honestly."*

### Scene 2 — Model & Dataset Selection (0:30 – 1:10)
- **On Screen:** Report Section 2 (model comparison table) and Figure 1 (`fig1_dataset_splits.png`).
- **Say:** *"I compared eight open-source candidates including Whisper Tiny through Medium, Wav2Vec2 XLS-R, IndicWav2Vec-Hindi, and IndicConformer. Whisper Small (~244M, Apache-2.0 on HF / MIT on GitHub) balanced a non-collapsed baseline, fine-tuning headroom, and free-GPU speed. For data, I chose public, non-gated Google FLEURS Hindi (`hi_in`, CC-BY-4.0): 2,777 measured 16 kHz samples, about 8.71 hours, with zero within- or cross-split audio duplicates and zero text overlaps. Two transparent catches: `datasets 3.6.0` required revision-pinned Parquet URLs with SoundFile decoding, and HF Parquet omits `speaker_id`, so speaker disjointness rests on the FLEURS paper."*

### Scene 3 — Normalization, LoRA & Training Rigor (1:10 – 1:55)
- **On Screen:** Report Section 4 & Figure 2 (`fig2_training_curves.png`).
- **Say:** *"I implemented deterministic Devanagari NFC normalization that removes invisible characters and aligns dandas and digits while preserving meaningful matras, halant, nukta, anusvara, chandrabindu, and visarga — keeping pairs like राज and राज़ distinct. I trained LoRA (`r=32`, `alpha=64`, `q_proj`/`v_proj`, 3.54M trainable parameters — 1.44%) in FP32 with AMP FP16 autocast, GradScaler-guarded LR stepping, exact final accumulation window scaling, and identical greedy decoding across every run. Over 5 epochs (35.7 minutes, peak 7.94 GiB VRAM, 664 updates, 1 skipped overflow), Epoch 1 spiked to 198% WER despite falling loss, then recovered sharply. Epoch 3 achieved the lowest normalized validation WER — 46.63% amp_fp16 and 46.71% reloaded in pure FP16, down from 66.81% — and was frozen under my pre-registered rule."*

### Scene 4 — Held-Out Test Results (`N = 418`) (1:55 – 2:45)
- **On Screen:** Figure 3 (`fig3_test_comparison_and_ci.png`) then Figure 4 (`fig4_diagnostics_shift.png`).
- **Say:** *"On the untouched 418-sample official test set — 417 short-form plus 1 long-form clip decoded identically in 30-second chunks — normalized WER fell from 66.42% to 47.99%, a 27.76% relative reduction with a paired bootstrap 95% CI of 14.64 to 22.87 percentage points. Normalized CER fell from 33.79% to 27.14%, a 19.68% relative reduction, with exact JiWER agreement. Repetition loops plummeted from 32 down to 2, and near-truncations fell from 57 to 30. However, diagnostics also revealed unwanted Latin tokens — such as `absolvi`, `prend`, and `absolute` on validation — jumping from 7 to 241 test utterances. I kept Epoch 3 frozen without tuning on test."*

### Scene 5 — Real-World Hindi Audio Demo & Honest Failure Analysis (2:45 – 3:45)
- **On Screen:** Figure 5 (`fig5_phase5_real_audio_demo.png`) and Kaggle Phase 5 output (audio players + table).
- **Say:** *"Next, I ran the frozen Epoch 3 adapter on four real-world Hindi clips totaling 20.76 seconds — noting references remain provisional until independently verified. Look at the nuanced picture: on clean Hindi, WER dropped from 50% to 16.67%; on conversational speech, 33.33% to 22.22%; and on noisy speech, 45.45% to 36.36%. Three out of four real-world clips improved! However, on the mixed Hindi-English clip, the fine-tuned model collapsed and output only 'absolve.' — 100% WER versus 36.36% baseline — and across clips I also saw unwanted tokens like `absolute`, `absolve`, and Cyrillic `еся`. Because one collapse dominates four short clips, the aggregate demo WER rose from 40.54% to 48.65% and CER from 14.37% to 47.90%. Inference took 1.88 seconds baseline versus 2.13 seconds fine-tuned."*
- **Action:** Play `clip1_clean.wav`, `clip3_mixed.wav`, and `clip4_noise.wav` (plus `clip2_conversation.wav` if time permits) so viewers hear both the improvements and the exact failure mode.

### Scene 6 — Hypotheses, Future Work & Closing (3:45 – 4:20)
- **On Screen:** Report Section 9 & `README.md` top links.
- **Say:** *"It's important to separate the statistically robust 27.76% relative gain on in-domain FLEURS read speech from the small real-world demo regression. My hypotheses — not yet established facts — are multilingual token hallucination from adapting on only 6.66 hours of monolingual read data, decoder conditioning or EOS sensitivity, potential label/tokenization subtleties, and domain shift on code-mixed Hindi-English. Next steps are auditing decoder conditioning and label construction, running token-level hallucination analysis, scaling to diverse Hindi and Hinglish corpora like Kathbath and IndicVoices, and merging LoRA weights for lower latency. All code, tests, reports, and links are below. Thank you!"*

---

## Recording & Publishing Checklist (Free Tools)
1. **Record** at 1080p using **OBS Studio** or Windows **`Win + G`** (mic + desktop audio).
2. **Upload** as **Unlisted / Public** YouTube (or Google Drive: *Anyone with the link*).
3. **Set Kaggle Notebook to Public**, push GitHub repo when ready, and verify **all 3 links in Incognito**.
4. **Paste final URLs** into the top placeholders of `README.md`, `docs/HindiASR_Final_Report.docx`, and re-export PDF before submitting.
