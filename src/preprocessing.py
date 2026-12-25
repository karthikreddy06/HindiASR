"""Reproducible dataset preprocessing and manifest generation for HindiASR Phase 1."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from src.audio import (
    canonical_waveform_sha256,
    decode_audio_bytes,
    resample_audio,
    to_mono,
    validate_waveform,
)
from src.normalization import normalize_for_eval, normalize_for_training

DEFAULT_EXPECTED_SPLIT_COUNTS: dict[str, int] = {
    "train": 2120,
    "validation": 239,
    "test": 418,
}


def build_fleurs_parquet_data_files(
    dataset_id: str = "google/fleurs",
    dataset_config: str = "hi_in",
    dataset_revision: str = "d5f215a493cfee7cb1c6cf53fca907904cd02f61",
    list_files_fn: Callable[[str, str], Sequence[str]] | None = None,
) -> dict[str, list[str]]:
    """Build revision-pinned `hf://datasets/` Parquet URLs per split.

    Works around `ValueError: BuilderConfig 'hi_in' not found` when loading
    `google/fleurs` from `refs/convert/parquet` via `datasets>=3.x`.
    """
    if list_files_fn is None:
        from huggingface_hub import HfApi

        api = HfApi()
        repo_files = api.list_repo_files(
            repo_id=dataset_id, repo_type="dataset", revision=dataset_revision
        )
    else:
        repo_files = list_files_fn(dataset_id, dataset_revision)

    data_files: dict[str, list[str]] = {}
    for split in ("train", "validation", "test"):
        prefix = f"{dataset_config}/{split}/"
        matched = sorted(
            f"hf://datasets/{dataset_id}@{dataset_revision}/{p}"
            for p in repo_files
            if p.startswith(prefix) and p.endswith(".parquet")
        )
        if not matched:
            raise FileNotFoundError(
                f"No Parquet files found for {dataset_id}@{dataset_revision} under '{prefix}'"
            )
        data_files[split] = matched
    return data_files


@dataclass(frozen=True)
class Phase1Config:
    """Locked Phase 1 dataset and preprocessing configuration."""

    model_id: str = "openai/whisper-small"
    model_revision: str = "973afd24965f72e36ca33b3055d56a652f456b4d"
    dataset_id: str = "google/fleurs"
    dataset_config: str = "hi_in"
    dataset_revision: str = "d5f215a493cfee7cb1c6cf53fca907904cd02f61"
    seed: int = 42
    target_sample_rate: int = 16000
    min_duration_s: float = 0.3
    max_duration_s: float = 30.0
    max_label_tokens: int = 448
    text_column: str = "raw_transcription"


def load_fleurs_parquet_dataset(
    config: Phase1Config = Phase1Config(),
    expected_counts: Mapping[str, int] | None = DEFAULT_EXPECTED_SPLIT_COUNTS,
    decode_audio: bool = False,
) -> Any:
    """Load `google/fleurs` (`hi_in`) via explicit revision-pinned Parquet URLs."""
    from datasets import Audio, load_dataset

    data_files = build_fleurs_parquet_data_files(
        dataset_id=config.dataset_id,
        dataset_config=config.dataset_config,
        dataset_revision=config.dataset_revision,
    )
    ds = load_dataset("parquet", data_files=data_files)
    if expected_counts:
        for split_name, expected in expected_counts.items():
            actual = len(ds[split_name])
            if actual != expected:
                raise AssertionError(
                    f"Unexpected row count for '{split_name}': expected {expected}, got {actual}"
                )
    if not decode_audio:
        for split_name in list(ds.keys()):
            ds[split_name] = ds[split_name].cast_column("audio", Audio(decode=False))
    return ds


def process_example(
    example: Mapping[str, Any],
    split: str,
    config: Phase1Config = Phase1Config(),
    tokenizer: Any | None = None,
    decode_fn: Callable[[bytes], tuple[Any, int]] = decode_audio_bytes,
) -> tuple[dict[str, Any], Any | None]:
    """Validate and preprocess one dataset example without silent drops.

    Returns `(manifest_record, mono_16k_waveform_or_none)`.
    """
    exclusion_reasons: list[str] = []
    rid = example.get("id")
    raw_text = example.get(config.text_column)
    clean_text = example.get("transcription")
    gender = example.get("gender")

    train_text = normalize_for_training(raw_text)
    eval_text = normalize_for_eval(raw_text)
    if not train_text:
        exclusion_reasons.append("empty_target_transcript")

    waveform = None
    sample_rate = 0
    audio_field = example.get("audio")
    try:
        if isinstance(audio_field, Mapping):
            if audio_field.get("array") is not None and audio_field.get("sampling_rate"):
                waveform = to_mono(audio_field["array"])
                sample_rate = int(audio_field["sampling_rate"])
            elif audio_field.get("bytes") is not None:
                waveform, sample_rate = decode_fn(audio_field["bytes"])
            else:
                raise ValueError("Audio dict missing both 'array' and 'bytes'")
        else:
            raise ValueError(f"Unsupported audio field type: {type(audio_field).__name__}")

        if sample_rate != config.target_sample_rate:
            waveform = resample_audio(
                waveform, orig_sr=sample_rate, target_sr=config.target_sample_rate
            )
            sample_rate = config.target_sample_rate
    except Exception as exc:  # noqa: BLE001 - capture per-sample decode errors explicitly
        exclusion_reasons.append(f"audio_decode_error:{type(exc).__name__}")
        waveform = None

    if waveform is not None:
        val = validate_waveform(
            waveform,
            sample_rate=sample_rate,
            expected_sr=config.target_sample_rate,
            min_duration_s=config.min_duration_s,
            max_duration_s=config.max_duration_s,
        )
        if not val.is_valid:
            exclusion_reasons.extend(val.reasons)
        audio_sha = canonical_waveform_sha256(waveform, sample_rate=sample_rate)
        duration_s = val.duration_s
        num_samples = val.num_samples
        peak_abs = val.peak_abs
        rms = val.rms
        audio_valid = val.is_valid
    else:
        audio_sha = None
        duration_s = 0.0
        num_samples = 0
        peak_abs = 0.0
        rms = 0.0
        audio_valid = False

    label_token_len: int | None = None
    if tokenizer is not None and train_text:
        ids = tokenizer(train_text).input_ids
        label_token_len = len(ids)
        if label_token_len > config.max_label_tokens:
            exclusion_reasons.append(f"token_overflow:{label_token_len}")

    record: dict[str, Any] = {
        "split": split,
        "id": rid,
        "gender": gender,
        "raw_transcription": raw_text,
        "transcription": clean_text,
        "normalized_train_text": train_text,
        "normalized_eval_text": eval_text,
        "sample_rate": sample_rate,
        "num_samples": num_samples,
        "duration_s": round(duration_s, 4),
        "peak_abs": round(peak_abs, 6),
        "rms": round(rms, 6),
        "audio_valid": audio_valid,
        "audio_sha256": audio_sha,
        "label_token_len": label_token_len,
        "keep": len(exclusion_reasons) == 0,
        "exclusion_reasons": exclusion_reasons,
    }
    return record, waveform


def write_jsonl_manifest(records: Sequence[Mapping[str, Any]], output_path: str | Path) -> Path:
    """Write reproducible UTF-8 JSONL manifest (one record per line)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(dict(rec), ensure_ascii=False) + "\n")
    return path


def save_json_report(payload: Mapping[str, Any], output_path: str | Path) -> Path:
    """Write formatted UTF-8 JSON report/config snapshot."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(dict(payload), f, ensure_ascii=False, indent=2)
    return path


def config_to_dict(config: Phase1Config) -> dict[str, Any]:
    """Serialize Phase1Config for manifest/report headers."""
    return asdict(config)
