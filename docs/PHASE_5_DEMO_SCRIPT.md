# Phase 5 — Real-World Hindi Audio Demonstration & Video Script

**Target Length:** 2.5–3 minutes | **Budget:** ₹0 | **Frozen Adapter:** Epoch 3 (`5a75ef383ddc2122`)

---

## 1. Recording Preparation (3–5 Real Hindi Clips, 5–15 s each)

Record on a phone/laptop microphone (**outside** FLEURS/Kathbath/Common Voice):
1. **Clean read Hindi** (control sentence)
2. **Natural conversational Hindi** (everyday speech)
3. **Code-mixed Hindi + English loanword** (realistic MySivi AI use case)
4. **Mild ambient noise** (real-world robustness check)

Supported formats: **`.wav`**, **`.mp3`**, **`.m4a`**. Write down the exact spoken Devanagari transcript for optional WER/CER scoring in `GROUND_TRUTH_MAP`.

Upload clips into `/kaggle/working/demo_audio/` (or attach as a Kaggle Input Dataset and set `AUDIO_DIR`).

## 2. Concise Video Recording Script (~2 min 45 sec)

| Timestamp | Visual On Screen | Talking Points |
| :--- | :--- | :--- |
| **0:00 – 0:20** | Repo `README.md` / Title slide | Introduce **HindiASR** for MySivi AI: goal is a controlled, reproducible ₹0 improvement in Hindi ASR using `openai/whisper-small` + LoRA on Kaggle free T4 GPUs. |
| **0:20 – 0:50** | `docs/RESEARCH.md` / Phase 1 audit output | Why `whisper-small` (non-collapsed baseline, fits T4, Apache-2.0/MIT) and `google/fleurs` `hi_in` (CC-BY-4.0, 2,777 samples / 8.71 h measured, 0 audio duplicates & 0 text overlaps across splits; note `speaker_id` absent in HF Parquet). Highlight NFC Devanagari normalization preserving matras, nukta, halant, chandrabindu. |
| **0:50 – 1:25** | `phase3_training_curves.png` | Show training: LoRA (`r=32`, `alpha=64`, `q_proj`/`v_proj`, **3.54M trainable = 1.44%**), 5 epochs in **35.7 min**, peak **7.94 GiB** VRAM, GradScaler skipped 1 overflow step (`664/665`). Explain why **Epoch 3** was frozen under the pre-registered lowest-norm-val-WER rule (`66.81% → 46.71%` val) — not cherry-picking Epoch 5 — and mention the Epoch 1 spike honestly. |
| **1:25 – 1:55** | `phase4_final_comparison.png` | Show **untouched held-out test (`N=418`)**: norm WER **`66.42% → 47.99%` (-27.76% rel., 95% CI `[14.64, 22.87]` pp)**, norm CER **`33.79% → 27.14%` (-19.68% rel., 95% CI `[3.42, 10.23]` pp)**, JiWER `all_match=True`. Short-form `417`: `66.07% → 47.85%`; long-form `1`: `118.31% → 67.61%`. Repetition loops **`32 → 2`**. |
| **1:55 – 2:30** | Kaggle Phase 5 cell (audio players + side-by-side transcripts) | **Play 2–3 real-world clips live** (clean Hindi, code-mixed/loanword, mild noise). Read baseline vs. fine-tuned transcripts side by side, including any mistakes honestly — no cherry-picking! Show WER/CER if ground truth provided. |
| **2:30 – 2:55** | `docs/PHASE_4_REPORT.md` Limitations | Candidly discuss key findings: (1) **spurious Latin script artifacts** rose (`7 → 241` on test, e.g., `absolvi`, `prend`, `absolute` on val) despite strong WER/CER gains; (2) unmerged LoRA latency (`147 s → 200 s`), solved by `merge_and_unload()`; (3) next steps: scale to Kathbath/IndicVoices, tune LR/beam search on validation only. Close with links. |

## 3. Recording & Publishing Checklist (Free Tools)

1. Record screen + system audio using **OBS Studio** or **Windows Snipping Tool / Game Bar (`Win+G`)** at 1080p.
2. Upload as **Unlisted / Public** on YouTube (preferred) or Google Drive (**Anyone with the link can view**).
3. Set the Kaggle notebook visibility to **Public** (Settings → Share → Public).
4. Test **both links in an Incognito browser window** before submitting.
5. Paste the verified links at the top of `README.md` and your final report.
