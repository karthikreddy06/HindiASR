"""Phase 2 zero-shot Whisper baseline evaluation utilities (validation split only).

Provides deterministic greedy decoding, explicit single-GPU FP16 placement,
controlled batch-size reduction on CUDA OOM (never dropping samples), corpus-level
raw/normalized WER & CER with optional JiWER cross-check, timing/RTF/VRAM logging,
and reproducible JSON/JSONL artifact serialization.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from src.metrics import evaluate_predictions
from src.normalization import normalize_for_eval


@dataclass(frozen=True)
class BaselineConfig:
    """Locked decoding and runtime configuration for zero-shot baseline evaluation."""

    model_id: str = "openai/whisper-small"
    model_revision: str = "973afd24965f72e36ca33b3055d56a652f456b4d"
    dataset_id: str = "google/fleurs"
    dataset_config: str = "hi_in"
    dataset_revision: str = "d5f215a493cfee7cb1c6cf53fca907904cd02f61"
    split: str = "validation"
    expected_samples: int = 239
    text_column: str = "raw_transcription"
    target_sample_rate: int = 16000
    language: str = "hi"
    task: str = "transcribe"
    num_beams: int = 1
    do_sample: bool = False
    max_new_tokens: int = 225
    dtype: str = "float16"
    device: str = "cuda:0"
    batch_size: int = 8
    min_batch_size: int = 1
    seed: int = 42


def assert_validation_only(split: str) -> None:
    """Guard against accidental test-split inference during Phase 2."""
    if split != "validation":
        raise ValueError(
            f"Phase 2 baseline evaluation is restricted to 'validation' only; got '{split}'."
        )


def is_cuda_oom_error(exc: BaseException) -> bool:
    """Detect CUDA out-of-memory exceptions without requiring torch import."""
    msg = str(exc).lower()
    return ("out of memory" in msg and "cuda" in msg) or exc.__class__.__name__ == "OutOfMemoryError"


def run_batched_inference(
    items: Sequence[Any],
    transcribe_batch_fn: Callable[[Sequence[Any]], Sequence[str]],
    initial_batch_size: int = 8,
    min_batch_size: int = 1,
    on_oom_cleanup: Callable[[], None] | None = None,
    progress_cb: Callable[[int, int, int], None] | None = None,
) -> tuple[list[str], list[int]]:
    """Run ordered batched inference with OOM backoff, never dropping samples.

    Returns `(predictions, batch_sizes_used)` where `len(predictions) == len(items)`.
    """
    if initial_batch_size < 1 or min_batch_size < 1 or min_batch_size > initial_batch_size:
        raise ValueError(
            f"Invalid batch size bounds: initial={initial_batch_size}, min={min_batch_size}"
        )

    n = len(items)
    predictions: list[str] = []
    batch_sizes_used: list[int] = []
    batch_size = initial_batch_size
    idx = 0

    while idx < n:
        end = min(idx + batch_size, n)
        chunk = items[idx:end]
        try:
            preds = list(transcribe_batch_fn(chunk))
            if len(preds) != len(chunk):
                raise RuntimeError(
                    f"Batch function returned {len(preds)} predictions for {len(chunk)} items."
                )
            predictions.extend(str(p) for p in preds)
            batch_sizes_used.append(len(chunk))
            idx = end
            if progress_cb is not None:
                progress_cb(idx, n, batch_size)
        except Exception as exc:
            if not is_cuda_oom_error(exc):
                raise
            if on_oom_cleanup is not None:
                on_oom_cleanup()
            if batch_size <= min_batch_size:
                raise RuntimeError(
                    f"CUDA OOM persisted at min_batch_size={min_batch_size} (index={idx})."
                ) from exc
            batch_size = max(min_batch_size, batch_size // 2)

    if len(predictions) != n:
        raise RuntimeError(f"Expected {n} predictions, collected {len(predictions)}.")
    return predictions, batch_sizes_used


def summarize_timing(
    total_audio_s: float,
    wall_time_s: float,
    peak_vram_gib: float | None = None,
) -> dict[str, float | None]:
    """Compute inference wall time, throughput, RTF, and peak VRAM summary."""
    rtf = (wall_time_s / total_audio_s) if total_audio_s > 0 else None
    return {
        "total_audio_s": round(total_audio_s, 4),
        "total_audio_hours": round(total_audio_s / 3600.0, 4),
        "wall_time_s": round(wall_time_s, 4),
        "real_time_factor": round(rtf, 6) if rtf is not None else None,
        "peak_vram_gib": round(peak_vram_gib, 4) if peak_vram_gib is not None else None,
    }


def verify_metrics_with_jiwer(
    references: Sequence[str],
    hypotheses: Sequence[str],
    metrics_payload: Mapping[str, Mapping[str, float | int]],
    tol_pp: float = 1e-3,
) -> dict[str, float | bool]:
    """Cross-check corpus WER/CER against `jiwer` for both raw and normalized tiers."""
    import jiwer

    raw_refs = [str(r).strip() for r in references]
    raw_hyps = [str(h).strip() for h in hypotheses]
    norm_refs = [normalize_for_eval(r) for r in raw_refs]
    norm_hyps = [normalize_for_eval(h) for h in raw_hyps]

    j_raw_wer = jiwer.wer(raw_refs, raw_hyps) * 100.0
    j_raw_cer = jiwer.cer(raw_refs, raw_hyps) * 100.0
    j_norm_wer = jiwer.wer(norm_refs, norm_hyps) * 100.0
    j_norm_cer = jiwer.cer(norm_refs, norm_hyps) * 100.0

    checks = {
        "raw_wer_match": abs(float(metrics_payload["raw_wer"]["error_rate_pct"]) - j_raw_wer) <= tol_pp,
        "raw_cer_match": abs(float(metrics_payload["raw_cer"]["error_rate_pct"]) - j_raw_cer) <= tol_pp,
        "norm_wer_match": abs(float(metrics_payload["normalized_wer"]["error_rate_pct"]) - j_norm_wer) <= tol_pp,
        "norm_cer_match": abs(float(metrics_payload["normalized_cer"]["error_rate_pct"]) - j_norm_cer) <= tol_pp,
    }
    return {
        "jiwer_normalized_wer_pct": round(j_norm_wer, 4),
        "jiwer_normalized_cer_pct": round(j_norm_cer, 4),
        "jiwer_raw_wer_pct": round(j_raw_wer, 4),
        "jiwer_raw_cer_pct": round(j_raw_cer, 4),
        "all_match": all(checks.values()),
        **checks,
    }


def save_baseline_artifacts(
    records: Sequence[Mapping[str, Any]],
    predictions: Sequence[str],
    config: BaselineConfig,
    output_dir: str | Path,
    timing: Mapping[str, Any],
    runtime_info: Mapping[str, Any],
    cross_check_jiwer: bool = True,
) -> dict[str, Any]:
    """Validate 1-to-1 sample alignment and persist predictions, metrics, and config."""
    assert_validation_only(config.split)
    if len(records) != len(predictions):
        raise ValueError(
            f"Record/prediction count mismatch: {len(records)} vs {len(predictions)}"
        )
    if config.expected_samples and len(records) != config.expected_samples:
        raise ValueError(
            f"Expected {config.expected_samples} '{config.split}' predictions, got {len(records)}"
        )

    references = [str(r[config.text_column]) for r in records]
    metrics = evaluate_predictions(references, predictions)
    jiwer_check = (
        verify_metrics_with_jiwer(references, predictions, metrics)
        if cross_check_jiwer
        else None
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "baseline_val_predictions.jsonl"
    metrics_path = out_dir / "baseline_val_metrics.json"

    with preds_path.open("w", encoding="utf-8") as f:
        for rec, ref, hyp in zip(records, references, predictions):
            row = {
                "id": rec.get("id"),
                "split": config.split,
                "duration_s": rec.get("duration_s"),
                "gender": rec.get("gender"),
                "reference_raw": ref,
                "prediction_raw": hyp,
                "reference_normalized": normalize_for_eval(ref),
                "prediction_normalized": normalize_for_eval(hyp),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    payload: dict[str, Any] = {
        "config": asdict(config),
        "num_samples": len(records),
        "metrics": metrics,
        "jiwer_cross_check": jiwer_check,
        "timing_and_memory": dict(timing),
        "runtime_info": dict(runtime_info),
        "predictions_path": str(preds_path),
    }
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return payload


def run_whisper_baseline_validation(
    records: Sequence[Mapping[str, Any]],
    waveforms: Sequence[Any],
    config: BaselineConfig = BaselineConfig(),
    output_dir: str | Path = "/kaggle/working/phase2_baseline",
) -> dict[str, Any]:
    """Execute single-GPU FP16 zero-shot Whisper baseline on the validation split."""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    assert_validation_only(config.split)
    if len(records) != len(waveforms):
        raise ValueError(f"records ({len(records)}) and waveforms ({len(waveforms)}) length mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for FP16 Whisper baseline evaluation.")

    device = torch.device(config.device)
    torch_dtype = torch.float16 if config.dtype == "float16" else torch.float32

    processor = WhisperProcessor.from_pretrained(
        config.model_id,
        revision=config.model_revision,
        language=config.language,
        task=config.task,
    )
    model = WhisperForConditionalGeneration.from_pretrained(
        config.model_id,
        revision=config.model_revision,
        torch_dtype=torch_dtype,
    ).to(device)
    model.eval()
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.generation_config.language = config.language
    model.generation_config.task = config.task

    actual_device = str(next(model.parameters()).device)
    actual_dtype = str(next(model.parameters()).dtype)
    if not actual_device.startswith(str(device)):
        raise RuntimeError(f"Expected model on {device}, found {actual_device}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    def _transcribe_chunk(chunk_wavs: Sequence[Any]) -> list[str]:
        inputs = processor.feature_extractor(
            list(chunk_wavs),
            sampling_rate=config.target_sample_rate,
            return_tensors="pt",
            return_attention_mask=True,
        )
        input_features = inputs.input_features.to(device=device, dtype=torch_dtype)
        attention_mask = inputs.attention_mask.to(device=device) if "attention_mask" in inputs else None
        gen_kwargs: dict[str, Any] = {
            "language": config.language,
            "task": config.task,
            "num_beams": config.num_beams,
            "do_sample": config.do_sample,
            "max_new_tokens": config.max_new_tokens,
        }
        if attention_mask is not None:
            gen_kwargs["attention_mask"] = attention_mask
        with torch.inference_mode():
            pred_ids = model.generate(input_features, **gen_kwargs)
        return processor.batch_decode(pred_ids, skip_special_tokens=True)

    t0 = time.perf_counter()
    preds, batch_sizes_used = run_batched_inference(
        waveforms,
        _transcribe_chunk,
        initial_batch_size=config.batch_size,
        min_batch_size=config.min_batch_size,
        on_oom_cleanup=torch.cuda.empty_cache,
    )
    torch.cuda.synchronize(device)
    wall_time_s = time.perf_counter() - t0
    peak_vram_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    total_audio_s = sum(float(r["duration_s"]) for r in records)

    runtime_info = {
        "device_requested": str(device),
        "device_actual": actual_device,
        "dtype_actual": actual_dtype,
        "gpu_name": torch.cuda.get_device_name(device),
        "batch_sizes_used": batch_sizes_used,
        "oom_backoff_triggered": any(b < config.batch_size for b in batch_sizes_used[:-1]),
        "decoding_args": {
            "language": config.language,
            "task": config.task,
            "num_beams": config.num_beams,
            "do_sample": config.do_sample,
            "max_new_tokens": config.max_new_tokens,
            "forced_decoder_ids": None,
        },
    }
    timing = summarize_timing(total_audio_s, wall_time_s, peak_vram_gib)
    return save_baseline_artifacts(
        records=records,
        predictions=preds,
        config=config,
        output_dir=output_dir,
        timing=timing,
        runtime_info=runtime_info,
        cross_check_jiwer=True,
    )
