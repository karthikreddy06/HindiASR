"""Dataset schema validation and automated leakage/integrity auditing.

Works purely on Python dicts/lists so all audit logic can be verified on CPU
with synthetic fixtures before running on Kaggle.

Notes:
- Never silently drops samples; exclusions are recorded with explicit reasons.
- Speaker overlap is checked ONLY when a speaker identifier field exists in the
  dataset records (e.g., `speaker_id`). `google/fleurs` Parquet omits
  `speaker_id`, so the audit explicitly reports `available: False`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping, Sequence

from src.audio import quantile_summary
from src.normalization import canonicalize_for_overlap

FLEURS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "id",
    "num_samples",
    "path",
    "audio",
    "transcription",
    "raw_transcription",
    "gender",
    "lang_id",
    "language",
    "lang_group_id",
)


def validate_schema(
    columns: Sequence[str],
    required_columns: Sequence[str] = FLEURS_REQUIRED_COLUMNS,
) -> dict[str, Any]:
    """Validate dataset columns against expected schema."""
    col_set = set(columns)
    req_set = set(required_columns)
    missing = sorted(req_set - col_set)
    extra = sorted(col_set - req_set)
    return {
        "is_valid": len(missing) == 0,
        "columns": list(columns),
        "missing_columns": missing,
        "extra_columns": extra,
        "has_speaker_id": any(k in col_set for k in ("speaker_id", "client_id", "speaker")),
    }


def detect_duplicate_hashes(
    records_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    hash_key: str = "audio_sha256",
) -> dict[str, Any]:
    """Detect within-split and cross-split duplicate audio waveform hashes."""
    within_split: dict[str, list[dict[str, Any]]] = {}
    hash_locations: dict[str, list[tuple[str, Any]]] = defaultdict(list)

    for split_name, records in records_by_split.items():
        local_map: dict[str, list[Any]] = defaultdict(list)
        for rec in records:
            digest = rec.get(hash_key)
            if not digest:
                continue
            rid = rec.get("id")
            local_map[digest].append(rid)
            hash_locations[digest].append((split_name, rid))

        dups = [
            {"hash": h, "ids": ids, "count": len(ids)}
            for h, ids in local_map.items()
            if len(ids) > 1
        ]
        within_split[split_name] = dups

    cross_split: list[dict[str, Any]] = []
    for digest, locs in hash_locations.items():
        splits = sorted({s for s, _ in locs})
        if len(splits) > 1:
            cross_split.append(
                {
                    "hash": digest,
                    "splits": splits,
                    "entries": [{"split": s, "id": rid} for s, rid in locs],
                }
            )

    return {
        "within_split": within_split,
        "within_split_duplicate_groups": {k: len(v) for k, v in within_split.items()},
        "cross_split_duplicates": cross_split,
        "cross_split_duplicate_count": len(cross_split),
    }


_PREFERRED_SPLIT_ORDER = ("train", "validation", "test")


def _ordered_splits(names: Iterable[str]) -> list[str]:
    rank = {name: idx for idx, name in enumerate(_PREFERRED_SPLIT_ORDER)}
    return sorted(names, key=lambda s: (rank.get(s, len(_PREFERRED_SPLIT_ORDER)), s))


def detect_transcript_overlap(
    records_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    text_key: str = "raw_transcription",
) -> dict[str, Any]:
    """Check exact and normalized transcript overlaps across split pairs."""
    split_names = _ordered_splits(records_by_split.keys())
    exact_sets: dict[str, set[str]] = {}
    norm_sets: dict[str, set[str]] = {}

    for s in split_names:
        exact_s: set[str] = set()
        norm_s: set[str] = set()
        for rec in records_by_split[s]:
            raw = rec.get(text_key)
            if raw is None:
                continue
            raw_str = str(raw).strip()
            if raw_str:
                exact_s.add(raw_str)
            norm_str = canonicalize_for_overlap(raw_str)
            if norm_str:
                norm_s.add(norm_str)
        exact_sets[s] = exact_s
        norm_sets[s] = norm_s

    exact_overlaps: dict[str, int] = {}
    norm_overlaps: dict[str, int] = {}
    norm_examples: dict[str, list[str]] = {}

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            pair_key = f"{a}_vs_{b}"
            ex_inter = exact_sets[a] & exact_sets[b]
            nm_inter = sorted(norm_sets[a] & norm_sets[b])
            exact_overlaps[pair_key] = len(ex_inter)
            norm_overlaps[pair_key] = len(nm_inter)
            norm_examples[pair_key] = nm_inter[:5]

    return {
        "text_key": text_key,
        "exact_overlap_counts": exact_overlaps,
        "normalized_overlap_counts": norm_overlaps,
        "normalized_overlap_examples": norm_examples,
    }


def detect_speaker_overlap(
    records_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    candidate_keys: Iterable[str] = ("speaker_id", "client_id", "speaker"),
) -> dict[str, Any]:
    """Check speaker overlap across splits ONLY if a speaker ID column exists."""
    speaker_key: str | None = None
    for recs in records_by_split.values():
        for rec in recs:
            for key in candidate_keys:
                if key in rec and rec[key] is not None:
                    speaker_key = key
                    break
            if speaker_key is not None:
                break
        if speaker_key is not None:
            break

    if speaker_key is None:
        return {
            "available": False,
            "speaker_key": None,
            "note": (
                "No speaker identifier column present in dataset records. "
                "Speaker-disjointness cannot be verified programmatically from "
                "metadata alone."
            ),
            "overlap_counts": {},
        }

    split_names = _ordered_splits(records_by_split.keys())
    speaker_sets = {
        s: {str(r[speaker_key]) for r in records_by_split[s] if r.get(speaker_key) is not None}
        for s in split_names
    }
    overlap_counts: dict[str, int] = {}
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            overlap_counts[f"{a}_vs_{b}"] = len(speaker_sets[a] & speaker_sets[b])

    return {
        "available": True,
        "speaker_key": speaker_key,
        "unique_speakers_per_split": {s: len(v) for s, v in speaker_sets.items()},
        "overlap_counts": overlap_counts,
    }


def audit_splits(
    records_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    text_key: str = "raw_transcription",
    max_duration_s: float = 30.0,
    min_duration_s: float = 0.3,
    max_label_tokens: int = 448,
) -> dict[str, Any]:
    """Produce a full automated audit report across train/validation/test splits."""
    per_split: dict[str, Any] = {}
    all_exclusions: list[dict[str, Any]] = []

    for split_name, records in records_by_split.items():
        durations: list[float] = []
        token_lengths: list[int] = []
        sr_counts: Counter[int] = Counter()
        gender_counts: Counter[str] = Counter()
        missing_transcription = 0
        missing_raw_transcription = 0
        invalid_audio = 0
        too_short = 0
        too_long = 0
        token_overflow = 0
        exclusion_reason_counts: Counter[str] = Counter()

        for rec in records:
            rid = rec.get("id")
            sr = rec.get("sample_rate")
            if sr is not None:
                sr_counts[int(sr)] += 1

            gender = rec.get("gender")
            if gender is not None:
                gender_counts[str(gender)] += 1

            dur = rec.get("duration_s")
            if dur is not None:
                dur_f = float(dur)
                durations.append(dur_f)
                if dur_f < min_duration_s:
                    too_short += 1
                if dur_f > max_duration_s:
                    too_long += 1

            t_len = rec.get("label_token_len")
            if t_len is not None:
                t_int = int(t_len)
                token_lengths.append(t_int)
                if t_int > max_label_tokens:
                    token_overflow += 1

            t_clean = rec.get("transcription")
            if t_clean is None or not str(t_clean).strip():
                missing_transcription += 1

            t_raw = rec.get("raw_transcription")
            if t_raw is None or not str(t_raw).strip():
                missing_raw_transcription += 1

            if rec.get("audio_valid") is False:
                invalid_audio += 1

            reasons = list(rec.get("exclusion_reasons") or [])
            if reasons:
                for reason in reasons:
                    exclusion_reason_counts[str(reason)] += 1
                all_exclusions.append({"split": split_name, "id": rid, "reasons": reasons})

        total_dur_s = sum(durations)
        per_split[split_name] = {
            "num_rows": len(records),
            "total_duration_s": round(total_dur_s, 2),
            "total_duration_hours": round(total_dur_s / 3600.0, 4),
            "duration_stats_s": quantile_summary(durations),
            "sample_rate_counts": dict(sr_counts),
            "gender_counts": dict(gender_counts),
            "missing_transcription": missing_transcription,
            "missing_raw_transcription": missing_raw_transcription,
            "invalid_audio_count": invalid_audio,
            "too_short_count": too_short,
            "too_long_count": too_long,
            "token_length_stats": quantile_summary([float(x) for x in token_lengths])
            if token_lengths
            else None,
            "token_overflow_count": token_overflow,
            "excluded_count": sum(1 for r in records if r.get("exclusion_reasons")),
            "exclusion_reason_counts": dict(exclusion_reason_counts),
        }

    return {
        "per_split": per_split,
        "duplicate_audio": detect_duplicate_hashes(records_by_split),
        "transcript_overlap": detect_transcript_overlap(records_by_split, text_key=text_key),
        "speaker_overlap": detect_speaker_overlap(records_by_split),
        "total_exclusions": len(all_exclusions),
        "exclusions": all_exclusions,
    }
