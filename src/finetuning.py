"""Phase 3 Whisper-Small LoRA fine-tuning, diagnostics, and checkpoint utilities.

Pure Python helpers stay CPU-testable without GPU or Hugging Face installs;
PyTorch/PEFT/Transformers imports happen lazily inside runtime functions.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from src.normalization import normalize_for_eval


@dataclass(frozen=True)
class TrainingConfig:
    """Locked Phase 3 LoRA fine-tuning configuration."""

    model_id: str = "openai/whisper-small"
    model_revision: str = "973afd24965f72e36ca33b3055d56a652f456b4d"
    dataset_id: str = "google/fleurs"
    dataset_config: str = "hi_in"
    dataset_revision: str = "d5f215a493cfee7cb1c6cf53fca907904cd02f61"
    expected_train_eligible: int = 2115
    expected_val_samples: int = 239
    text_column: str = "raw_transcription"
    target_sample_rate: int = 16000
    language: str = "hi"
    task: str = "transcribe"
    num_beams: int = 1
    do_sample: bool = False
    max_new_tokens: int = 225
    max_label_tokens: int = 448
    # LoRA
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    lora_bias: str = "none"
    # Optimization
    device: str = "cuda:0"
    batch_size: int = 8
    min_batch_size: int = 1
    grad_accum_steps: int = 2
    eval_batch_size: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    max_grad_norm: float = 1.0
    max_epochs: int = 5
    early_stopping_patience: int = 2
    seed: int = 42
    output_dir: str = "/kaggle/working/phase3_finetuning"
    resume_from_checkpoint: str | None = None


def _script_char_counts(text: str) -> dict[str, int]:
    counts = {"devanagari": 0, "latin": 0, "arabic_urdu": 0, "digit": 0, "other": 0}
    for ch in text:
        if ch.isspace():
            continue
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            counts["devanagari"] += 1
        elif ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            counts["latin"] += 1
        elif 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F:
            counts["arabic_urdu"] += 1
        elif ch.isdigit():
            counts["digit"] += 1
        else:
            counts["other"] += 1
    return counts


def _has_ngram_repetition(text: str, n: int = 3, min_repeats: int = 3) -> bool:
    tokens = text.split()
    if len(tokens) < n * min_repeats:
        return False
    ngrams = Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
    return max(ngrams.values(), default=0) >= min_repeats


def _has_adjacent_word_loop(text: str, min_run: int = 4) -> bool:
    tokens = text.split()
    run = 1
    for i in range(1, len(tokens)):
        if tokens[i] == tokens[i - 1]:
            run += 1
            if run >= min_run:
                return True
        else:
            run = 1
    return False


def analyze_prediction_diagnostics(
    rows: Sequence[Mapping[str, Any]],
    max_new_tokens_proxy_chars: int = 450,
    tokenizer: Any | None = None,
    max_new_tokens: int = 225,
) -> dict[str, Any]:
    """Validation-only diagnostic over baseline prediction JSONL rows.

    Flags empty outputs, repetition loops, near-truncation, non-Devanagari
    script drift, and transcript-length mismatches without touching test data.
    """
    n = len(rows)
    if n == 0:
        return {"num_samples": 0}

    empty_count = 0
    repetition_count = 0
    near_truncation_count = 0
    short_ratio_count = 0  # hyp/ref < 0.5
    long_ratio_count = 0   # hyp/ref > 1.5
    extreme_long_count = 0 # hyp/ref > 2.0
    non_devanagari_dominant = 0
    latin_present_count = 0
    arabic_urdu_present_count = 0
    length_ratios: list[float] = []
    flagged_examples: list[dict[str, Any]] = []

    for row in rows:
        raw_pred = str(row.get("prediction_raw") or "")
        ref_norm = str(row.get("reference_normalized") or normalize_for_eval(row.get("reference_raw")))
        pred_norm = str(row.get("prediction_normalized") or normalize_for_eval(raw_pred))
        flags: list[str] = []

        if not pred_norm.strip():
            empty_count += 1
            flags.append("empty")

        rep = _has_ngram_repetition(pred_norm, n=3, min_repeats=3) or _has_adjacent_word_loop(
            pred_norm, min_run=4
        )
        if rep:
            repetition_count += 1
            flags.append("repetition")

        trunc = False
        if tokenizer is not None and raw_pred.strip():
            tok_len = len(tokenizer(raw_pred, add_special_tokens=False).input_ids)
            if tok_len >= max_new_tokens - 2:
                trunc = True
        elif len(raw_pred) >= max_new_tokens_proxy_chars:
            trunc = True
        if trunc:
            near_truncation_count += 1
            flags.append("near_truncation")

        sc = _script_char_counts(pred_norm)
        total_alpha = sc["devanagari"] + sc["latin"] + sc["arabic_urdu"]
        if total_alpha > 0 and sc["devanagari"] / total_alpha < 0.5:
            non_devanagari_dominant += 1
            flags.append("non_devanagari_dominant")
        if sc["latin"] > 0:
            latin_present_count += 1
        if sc["arabic_urdu"] > 0:
            arabic_urdu_present_count += 1
            flags.append("arabic_urdu_script")

        ref_words = len(ref_norm.split())
        hyp_words = len(pred_norm.split())
        if ref_words > 0:
            ratio = hyp_words / ref_words
            length_ratios.append(ratio)
            if ratio < 0.5:
                short_ratio_count += 1
                flags.append("length_lt_0.5x")
            if ratio > 1.5:
                long_ratio_count += 1
            if ratio > 2.0:
                extreme_long_count += 1
                flags.append("length_gt_2.0x")

        if flags and len(flagged_examples) < 10:
            flagged_examples.append(
                {
                    "id": row.get("id"),
                    "flags": flags,
                    "ref_words": ref_words,
                    "hyp_words": hyp_words,
                    "reference_normalized": ref_norm[:180],
                    "prediction_normalized": pred_norm[:180],
                }
            )

    sr = sorted(length_ratios)

    def _pct(p: float) -> float:
        if not sr:
            return 0.0
        idx = (len(sr) - 1) * p
        lo, hi = math.floor(idx), math.ceil(idx)
        return sr[lo] if lo == hi else sr[lo] + (sr[hi] - sr[lo]) * (idx - lo)

    return {
        "num_samples": n,
        "empty_count": empty_count,
        "repetition_count": repetition_count,
        "near_truncation_count": near_truncation_count,
        "non_devanagari_dominant_count": non_devanagari_dominant,
        "latin_script_present_count": latin_present_count,
        "arabic_urdu_script_present_count": arabic_urdu_present_count,
        "length_ratio_lt_0_5": short_ratio_count,
        "length_ratio_gt_1_5": long_ratio_count,
        "length_ratio_gt_2_0": extreme_long_count,
        "length_ratio_stats": {
            "min": round(sr[0], 4) if sr else 0.0,
            "p50": round(_pct(0.50), 4),
            "mean": round(sum(sr) / len(sr), 4) if sr else 0.0,
            "p95": round(_pct(0.95), 4),
            "max": round(sr[-1], 4) if sr else 0.0,
        },
        "flagged_examples_sample": flagged_examples,
    }


def strip_single_leading_bos(label_ids: Sequence[int], bos_token_id: int) -> list[int]:
    """Strip one leading BOS token if present so Whisper shifts labels cleanly."""
    ids = list(label_ids)
    if ids and ids[0] == bos_token_id:
        return ids[1:]
    return ids


def pad_and_mask_labels(
    label_seqs: Sequence[Sequence[int]],
    pad_token_id: int,
    bos_token_id: int | None = None,
    ignore_index: int = -100,
) -> list[list[int]]:
    """Strip single leading BOS (if requested), right-pad, and mask pad tokens to -100."""
    processed = [
        strip_single_leading_bos(seq, bos_token_id) if bos_token_id is not None else list(seq)
        for seq in label_seqs
    ]
    if not processed:
        return []
    max_len = max(len(s) for s in processed)
    batch: list[list[int]] = []
    for seq in processed:
        pad_len = max_len - len(seq)
        batch.append(seq + [ignore_index] * pad_len)
    return batch


def validate_smoke_test_result(loss_value: float, adapter_grad_norms: Sequence[float]) -> dict[str, Any]:
    """Assert finite loss and at least one nonzero adapter gradient."""
    is_finite = math.isfinite(loss_value)
    nonzero_grads = sum(1 for g in adapter_grad_norms if math.isfinite(g) and g > 0.0)
    non_finite_grads = sum(1 for g in adapter_grad_norms if not math.isfinite(g))
    max_grad = max((g for g in adapter_grad_norms if math.isfinite(g)), default=0.0)
    passed = is_finite and non_finite_grads == 0 and nonzero_grads > 0
    if not passed:
        raise RuntimeError(
            f"Smoke test failed: loss={loss_value}, nonzero_grads={nonzero_grads}, "
            f"non_finite_grads={non_finite_grads}"
        )
    return {
        "passed": passed,
        "loss": round(float(loss_value), 6),
        "num_adapter_tensors_with_grad": len(adapter_grad_norms),
        "nonzero_grad_tensors": nonzero_grads,
        "non_finite_grad_tensors": non_finite_grads,
        "max_grad_norm": round(float(max_grad), 6),
    }


def is_better_checkpoint(
    val_wer: float,
    val_cer: float,
    val_loss: float,
    best_wer: float,
    best_cer: float,
    best_loss: float,
) -> bool:
    """Primary selection: lowest normalized validation WER (tie-break CER, then loss)."""
    if val_wer < best_wer - 1e-9:
        return True
    if abs(val_wer - best_wer) <= 1e-9:
        if val_cer < best_cer - 1e-9:
            return True
        if abs(val_cer - best_cer) <= 1e-9 and val_loss < best_loss - 1e-9:
            return True
    return False


def build_lora_config_dict(cfg: TrainingConfig = TrainingConfig()) -> dict[str, Any]:
    """Return `peft.LoraConfig` kwargs without `task_type` for Whisper `input_features` safety."""
    return {
        "r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "lora_dropout": cfg.lora_dropout,
        "target_modules": list(cfg.target_modules),
        "bias": cfg.lora_bias,
    }


def compute_trainable_stats(model: Any) -> dict[str, Any]:
    """Count total and trainable parameters and percentage."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_pct": round(pct, 4),
    }


def config_dict(cfg: TrainingConfig) -> dict[str, Any]:
    """Serialize TrainingConfig to plain JSON-compatible dict."""
    return asdict(cfg)
