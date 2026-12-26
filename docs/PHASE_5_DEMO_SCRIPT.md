# Phase 5 — Exact 3–5 Minute Video Recording Script & Instructions

**Target Length:** ~4 min 15 sec (strictly inside 3–5 min) | **Budget:** ₹0 | **Frozen Adapter:** Epoch 3 (`5a75ef383ddc2122`)

> **Privacy Reminder:** Only include your own voice recordings once you are comfortable publishing them (Unlisted/Public YouTube or Drive *Anyone with link*). Raw voice files are **not** committed to GitHub or included in the artifact ZIP by default.

---

## Screen-by-Screen Recording Script (4 min 15 sec)

### Scene 1 — Opening & Problem Context (0:00 – 0:30)
- **On Screen:** `README.md` or Page 1 banner of `docs/HindiASR_Final_Report.pdf` (headline KPIs visible).
- **Say:** *"Hi, I'm [Name]. This is HindiASR, my applied AI research assignment for MySivi AI. My goal was to achieve a measurable, statistically validated improvement in Hindi Automatic Speech Recognition on a ₹0 budget within three days — prioritizing scientific rigor, clean experimental controls, and transparent error analysis over UI complexity."*

### Scene 2 — Model & Dataset Selection (0:30 – 1:15)
- **On Screen:** Scroll to Report Section 2 (model table) and Figure 1 (`fig1_dataset_splits.png`).
- **Say:** *"I evaluated eight open-source models including Whisper Tiny through Medium, Wav2Vec2 XLS-R, IndicWav2Vec-Hindi, and IndicConformer. Whisper Small (~244M parameters, Apache-2.0 on HF / MIT on GitHub) struck the right balance: Tiny and Base risk decoding collapse, Wav2Vec2 XLS-R lacks a pretrained Hindi CTC head, and larger models strain free T4 time budgets. For data, I selected Google FLEURS Hindi (`hi_in`, CC-BY-4.0) because it is public, non-gated, and 16 kHz. On Kaggle I audited all 2,777 samples — about 8.71 hours — confirming zero within- or cross-split audio duplicates and zero text overlaps. Two important transparency catches: first, `datasets 3.6.0` required resolving revision-pinned Parquet URLs via `HfApi` with SoundFile decoding; second, the HF Parquet schema omits `speaker_id`, so speaker disjointness rests on the FLEURS paper rather than a metadata assertion."*

### Scene 3 — Normalization, LoRA Setup & Training Protocol (1:15 – 2:00)
- **On Screen:** Report Section 4 (normalization & hyperparameter table) or `src/normalization.py`.
- **Say:** *"Hindi WER is sensitive to Unicode inconsistencies, so I implemented deterministic NFC normalization that strips invisible characters, aligns danda punctuation, and converts Devanagari digits — while strictly preserving meaningful matras, halant, nukta, anusvara, chandrabindu, and visarga so distinctions like राज versus राज़ stay intact. I kept Whisper Small locked with LoRA (`r=32`, `alpha=64`, targeting `q_proj` and `v_proj`), training just 3.54 million parameters — 1.44% of the model. To avoid silent training bugs, I kept trainable weights in FP32 with AMP FP16 autocast, guarded LR stepping with GradScaler overflow checks, scaled the final incomplete accumulation window exactly, and used identical greedy decoding across every baseline and fine-tuned evaluation."*

### Scene 4 — Training Curves & Validation Selection (2:00 – 2:40)
- **On Screen:** Figure 2 (`fig2_training_curves.png`).
- **Say:** *"Training completed 5 epochs on one Tesla T4 in 35.7 minutes, peaking at 7.94 GiB VRAM with 664 successful updates and 1 overflow step cleanly skipped. At Epoch 1, teacher-forced validation loss dropped to 0.65, yet autoregressive WER spiked to 198% — likely temporary EOS-stopping miscalibration, though I note that as a hypothesis since per-epoch texts weren't saved. By Epoch 2 WER fell to 50.06%, and Epoch 3 hit the lowest normalized validation WER at 46.63% — 46.71% when reloaded in pure FP16, down from 66.81% baseline. Even though CER kept improving through Epoch 5, I strictly retained Epoch 3 under my pre-registered selection rule."*

### Scene 5 — Held-Out Test Results & Error Analysis (2:40 – 3:30)
- **On Screen:** Figure 3 (`fig3_test_comparison_and_ci.png`) then Figure 4 (`fig4_diagnostics_shift.png`).
- **Say:** *"The official 418-sample test set — 417 short-form clips plus 1 long-form clip handled identically in non-overlapping 30-second chunks — was evaluated strictly once. Normalized WER dropped from 66.42% to 47.99% — a 27.76% relative reduction, with a paired bootstrap 95% confidence interval of 14.64 to 22.87 percentage points. Normalized CER fell from 33.79% to 27.14%, a 19.68% relative reduction, and all metrics matched JiWER exactly. Repetition loops plummeted from 32 down to 2, and near-truncations fell from 57 to 30. Crucially, error diagnostics also caught a regression: unwanted Latin tokens such as `absolvi`, `prend`, and `absolute` jumped from 7 to 241 test utterances. I kept Epoch 3 frozen and reported this transparently rather than tuning on test data."*

### Scene 6 — Live Real-World Hindi Audio Demonstration (3:30 – 4:10)
- **On Screen:** Kaggle notebook Phase 5 output (`phase5-demo`) showing audio players and side-by-side table.
- **Say:** *"Finally, here is the frozen Epoch 3 adapter running pure FP16 inference on four real-world Hindi recordings: clean speech, conversation, code-mixed Hindi-English, and mild ambient noise."*
- **Action:** Play **clip1_clean**, **clip3_mixed**, and **clip4_noise** (and **clip2_conversation** if time permits). Pause briefly after each so the viewer hears audio and reads baseline vs. fine-tuned transcripts side by side — point out **both** wins and any mistakes honestly!

### Scene 7 — Limitations & Closing (4:10 – 4:25)
- **On Screen:** Report Section 9 / `README.md` top links.
- **Say:** *"To close: 47.99% greedy WER is a strong research gain on 6.66 hours of read speech, not yet production accuracy. Next steps are scaling to larger Hindi corpora like Kathbath and IndicVoices, mitigating multilingual Latin-token leakage, tuning decoding on validation, and merging LoRA weights to eliminate the unmerged inference overhead. All code, tests, reports, and the public Kaggle notebook are linked below. Thank you!"*

---

## Recording & Publishing Checklist (Free Tools)
1. **Record** at 1080p using **OBS Studio** or Windows **`Win + G`** (capture both mic + desktop/system audio).
2. **Upload** to YouTube (**Unlisted** or **Public**) or Google Drive (**Anyone with the link can view**).
3. **Share Kaggle Notebook** as **Public** (Settings → Share → Public).
4. **Verify both links in an Incognito browser window** before submitting.
5. **Paste final URLs** at the top of `README.md` and `docs/HindiASR_Final_Report.docx` / regenerate PDF if desired.
