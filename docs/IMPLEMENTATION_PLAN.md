# Implementation Plan and Risk Register — HindiASR

**Budget:** ₹0 | **Timeline:** December 25–27, 2026 (3 days) | **Primary Compute:** Kaggle Free GPU (`T4 x2`, using 1×T4 initially) | **Fallback Compute:** Google Colab Free GPU (`1×T4`)

---

## 1. Initial Training Configuration (`whisper-small` + LoRA)

All parameters are starting points justified by ~2,120 train utterances (~3.5 h) on a single 16 GB T4. Changes are guided **solely by validation metrics**.

| Parameter | Initial Value | Rationale |
| :--- | :--- | :--- |
| Base Model | `openai/whisper-small` | ~244M, Apache-2.0 (HF) / MIT (repo), balanced baseline & headroom |
| Precision | `fp16=True` | Native T4 Tensor Core acceleration |
| Fine-Tuning Method | LoRA (`peft.LoraConfig`) | Freeze base; low overfitting & ~10–15 MB checkpoints |
| LoRA Rank (`r`) | `32` | Standard ASR adaptation capacity (~1–2% trainable) |
| LoRA Alpha (`lora_alpha`) | `64` | Scaling factor `alpha/r = 2.0` |
| LoRA Dropout | `0.05` | Mild regularization for ~3.5 h train set |
| Target Modules | `["q_proj", "v_proj"]` | Encoder + decoder attention projections (PEFT Whisper standard) |
| LoRA Bias | `"none"` | Keep base bias frozen |
| Per-Device Train Batch | `8` | Fits comfortably inside 16 GB T4 |
| Gradient Accumulation | `2` | Effective batch size = `16` (~133 steps/epoch) |
| Per-Device Eval Batch | `8` | Fast greedy generation validation |
| Learning Rate | `1e-4` | Safe higher LR typical for LoRA vs. full FT (`1e-5`) |
| LR Scheduler | `linear` (or `cosine`) with warmup | Warmup smooths initial adapter updates |
| Warmup Ratio | `0.10` | ~10% of total steps |
| Weight Decay | `0.01` | Mild regularization |
| Max Epochs | `5` (~665 steps) | Enough to reach convergence/plateau on small set |
| Eval / Save Strategy | `"epoch"` (or every `~65–133` steps) | Select best checkpoint by normalized val WER |
| Early Stopping | Patience = `2` evals (no val WER improvement) | Limits overfitting & saves GPU quota |
| `load_best_model_at_end` | `True` (`metric_for_best_model="wer"`, `greater_is_better=False`) | Guarantees best val checkpoint |
| `save_total_limit` | `2` | Protects Kaggle 20 GB `/kaggle/working` quota |
| `gradient_checkpointing` | `False` initially (enable if VRAM > 12 GB) | Faster step speed when VRAM permits |
| `dataloader_num_workers` | `2` | Avoids Kaggle CPU/RAM throttling |
| Seed | `42` | Reproducibility |

### Optional Single-Factor Ablation (Time Permitting, Validation Only)

If initial 5-epoch run finishes fast (~30–45 min) and shows healthy learning curve:
1. **Ablation A (Capacity):** `target_modules=["q_proj", "k_proj", "v_proj", "out_proj"]` vs `["q_proj", "v_proj"]`.
2. **Ablation B (LR):** `5e-5` vs `1e-4` vs `2e-4` (if curve underfits or spikes).
3. **Ablation C (Data Augmentation, if Kathbath accessible):** Add e.g. 5–10 h subset of `ai4bharat/Kathbath` (`hindi` `train`) strictly to training split and re-evaluate on FLEURS `validation`.

---

## 2. Reduced-Compute Fallback Configuration

Trigger if Kaggle quota runs low, Colab free T4 disconnects repeatedly, or OOM occurs:

| Parameter | Primary | Fallback A (OOM / Memory) | Fallback B (Severe Quota / Time) |
| :--- | :--- | :--- | :--- |
| Base Model | `openai/whisper-small` | `openai/whisper-small` | `openai/whisper-small` (or `whisper-base` last resort) |
| Method | LoRA FP16 (`r=32`) | LoRA FP16 (`r=16`, `q/v`) | LoRA FP16 (`r=16`, `q/v`) |
| `per_device_train_batch_size` | `8` | `4` (or `2`) | `4` |
| `gradient_accumulation_steps` | `2` (eff 16) | `4` (or `8`, eff 16) | `4` |
| `gradient_checkpointing` | `False` | `True` (+ `enable_input_require_grads()`) | `True` |
| `per_device_eval_batch_size` | `8` | `4` | `4` |
| Epochs | `5` | `4` | `3` |
| Eval Frequency | Every epoch | Every epoch | End of epochs 2 & 3 + baseline |

---

## 3. Checkpoint Persistence and Recovery Plan

1. Save compact LoRA adapter weights (`model.save_pretrained`) + trainer state (`optimizer.pt`, `scheduler.pt`, `rng_state.pth`) + `metrics.json` inside `/kaggle/working/outputs/run_<id>/`.
2. Set `save_total_limit=2` to keep disk usage well under Kaggle's 20 GB limit.
3. Run full training via Kaggle **Save & Run All (Commit)** so execution survives browser tab closure.
4. Keep an explicit `RESUME_FROM_CHECKPOINT = None` config switch at the top of the notebook to resume cleanly from an attached prior version output.
5. On Colab fallback, mount Google Drive and point `output_dir` to `/content/drive/MyDrive/HindiASR/checkpoints/`.

---

## 4. Risk Register

| Risk | Likelihood | Impact | Practical Mitigation |
| :--- | :--- | :--- | :--- |
| **Dataset access / gating failure** | Low (FLEURS) / Med (Kathbath) | High | Primary dataset `google/fleurs` (`hi_in`) is non-gated; use `revision="refs/convert/parquet"` to bypass deprecated loading scripts. Keep Kathbath strictly optional. |
| **GPU quota / session timeout** | Medium | High | Use Kaggle free `T4 x2` (~30 h/wk fixed quota, 12 h session, background commit); track GPU minutes; run small 20-step smoke test before full run; keep Colab free T4 as backup. |
| **Dependency compatibility (`datasets` v4 / `torchcodec` / `peft`)** | High | Medium | Explicitly handle `datasets>=4.0` audio breaking change (`Audio(decode=False)` + `soundfile`, or pin `datasets>=3.2,<4.0`). Test `peft` + `Seq2SeqTrainer` + `generate()` in a 1-batch sanity check before training. Pin versions in notebook header. |
| **CUDA out-of-memory (OOM)** | Low–Med | Medium | Start with `whisper-small` FP16 LoRA (`bs=8`, peak est. 5–8 GB on 16 GB T4). On OOM, drop to `bs=4`, `grad_accum=4`, enable `gradient_checkpointing`, clear CUDA cache before eval. |
| **Training instability / loss divergence / decoding loops** | Medium | Medium | Mask pad tokens with `-100`, verify `language="hi"` / `task="transcribe"` prompt tokens, apply `warmup_ratio=0.10`, `max_grad_norm=1.0`, inspect decoded validation samples after epoch 1, lower LR to `5e-5` if spiking. |
| **Data leakage (speaker/sentence/duplicate)** | Low | Critical | Use official FLEURS splits (speaker-disjoint per arXiv:2205.12446; note HF Parquet omits `speaker_id`); enforce automated Phase 1 checks on normalized text and canonical decoded waveform SHA-256 hashes; keep `test` isolated from development and hyperparameter selection. |
| **Lack of measurable improvement** | Medium | High | Verify zero-shot baseline decoding is properly forced to Hindi (not English translation or Urdu script); if FLEURS-only LoRA plateaus or slightly regresses, run validation-guided LR/module ablations (`q,k,v,out`, `r=64`, `lr=5e-5/2e-4`), try full-FT comparison on `whisper-small` (~9–12 GB VRAM fits T4!), or augment `train` with a small Kathbath/OpenSLR 103 Hindi slice. Report negative findings honestly if they occur. |
| **Deadline constraints (Dec 27, 2026)** | Medium | High | Strictly scope MVP first (baseline → 1 clean LoRA run → untouched test eval → error analysis → video → report) before any optional ablations or augmentation. |
| **Public notebook & video accessibility** | Low | High | Verify Kaggle/Colab notebook set to **Public** and demo video link set to **Public / Anyone with link** in an incognito browser before submission; place both links at the top of `README.md` and final report. |

---

## 5. Phased Execution Timeline (Dec 25–27, 2026)

| Phase | Target Window | Key Deliverables | Exit Gate |
| :--- | :--- | :--- | :--- |
| **Phase 0 (Current)** | Dec 25 evening | Hardware audit, model/dataset/compute research, experimental protocol, implementation plan, Phase 0 report, local Git commit | **Stop & await user approval** |
| **Phase 1: Data, Env & Audit** | Dec 25–26 | Modular `src/` pipeline, CPU unit tests, pinned `requirements.txt`, self-contained Kaggle notebook (`notebooks/HindiASR_Finetuning.ipynb`), live HF metadata check, Kaggle dataset auditing & visualizations (no full baseline/training yet) | Verified clean splits, manifests, & reproducible preprocessing on Kaggle |
| **Phase 2: Fine-Tuning & Selection** | Dec 26 afternoon–evening | Smoke test LoRA forward/backward/generate; run 5-epoch FP16 LoRA (`r=32`); optional 1–2 validation-only ablations (or Kathbath/Full-FT fallback if needed); pick single best checkpoint by normalized val WER | Learning curves + frozen best adapter checkpoint |
| **Phase 3: Final Eval, Analysis & Demo** | Dec 27 morning | Single final eval of winning checkpoint on untouched `test` (raw + normalized WER/CER, bootstrap CIs); qualitative error analysis & slices; record & verify 3–5 real-audio Hindi demo clips + public demo video | Complete test metrics, error table, public notebook & video links |
| **Phase 4: Final Report & Submission QA** | Dec 27 afternoon | Final comprehensive research report with public links at top; update `README.md`; verify reproducibility, incognito link checks, and final clean Git commit | Ready for MySivi AI submission |
