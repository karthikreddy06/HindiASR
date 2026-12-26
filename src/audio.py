"""Audio decoding, validation, mono conversion, resampling, and canonical hashing.

Designed to work cleanly without `torchcodec`/FFmpeg by decoding Parquet audio
bytes via `soundfile` on Kaggle, while remaining importable with stdlib-only
Python for lightweight local CPU unit tests.
"""

from __future__ import annotations

import hashlib
import io
import math
import struct
from dataclasses import dataclass
from typing import Any, Sequence

try:
    import numpy as np
except ImportError:  # pragma: no cover - minimal local env fallback
    np = None  # type: ignore[assignment]


@dataclass(frozen=True)
class AudioValidationResult:
    """Result of validating a single decoded waveform."""

    is_valid: bool
    reasons: tuple[str, ...]
    duration_s: float
    sample_rate: int
    num_samples: int
    peak_abs: float
    rms: float


def _as_2d_samples(samples: Any, channels_first: bool = False) -> list[list[float]]:
    """Return nested list shaped `(num_frames, num_channels)` for stdlib fallback."""
    if np is not None and isinstance(samples, np.ndarray):
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 1:
            return arr[:, None].tolist()
        if arr.ndim == 2:
            if channels_first:
                arr = arr.T
            return arr.tolist()
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")

    data = list(samples)
    if not data:
        return []
    first = data[0]
    if isinstance(first, (int, float)):
        return [[float(x)] for x in data]
    if channels_first:
        num_ch = len(data)
        num_fr = len(data[0])
        return [[float(data[c][t]) for c in range(num_ch)] for t in range(num_fr)]
    return [[float(v) for v in row] for row in data]


def to_mono(samples: Any, channels_first: bool = False) -> Any:
    """Convert 1D or 2D multi-channel audio waveform to 1D mono float32."""
    if np is not None and isinstance(samples, np.ndarray):
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 1:
            return arr
        if arr.ndim == 2:
            axis = 0 if channels_first else 1
            return np.mean(arr, axis=axis, dtype=np.float32)
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")

    frames = _as_2d_samples(samples, channels_first=channels_first)
    return [sum(frame) / len(frame) for frame in frames]


def _to_float_list(samples: Any) -> list[float]:
    if np is not None and isinstance(samples, np.ndarray):
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D mono waveform, got shape {arr.shape}")
        return arr.tolist()
    return [float(x) for x in samples]


def decode_audio_bytes(
    audio_bytes: bytes,
) -> tuple[Any, int]:
    """Decode audio bytes (FLAC/WAV/OGG) to mono float32 using `soundfile`."""
    try:
        import soundfile as sf
    except ImportError as exc:
        raise ImportError(
            "Decoding audio bytes requires `soundfile`. Install dependencies "
            "from requirements.txt on Kaggle."
        ) from exc

    data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    mono = to_mono(data, channels_first=False)
    return mono, int(sr)


def resample_audio(samples: Any, orig_sr: int, target_sr: int = 16000) -> Any:
    """Resample 1D mono audio to `target_sr` using `scipy.signal.resample_poly` or `librosa`."""
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Sample rates must be positive, got {orig_sr} -> {target_sr}")
    if orig_sr == target_sr:
        if np is not None:
            return np.asarray(samples, dtype=np.float32)
        return _to_float_list(samples)

    if np is None:
        raise ImportError("Resampling requires `numpy` and `scipy` (or `librosa`).")

    arr = np.asarray(samples, dtype=np.float32)
    try:
        from scipy.signal import resample_poly

        g = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(orig_sr) // g
        return resample_poly(arr, up, down).astype(np.float32, copy=False)
    except ImportError:
        import librosa

        return librosa.resample(arr, orig_sr=orig_sr, target_sr=target_sr).astype(
            np.float32, copy=False
        )


def validate_waveform(
    samples: Any,
    sample_rate: int,
    expected_sr: int = 16000,
    min_duration_s: float = 0.3,
    max_duration_s: float = 30.0,
    silence_peak_threshold: float = 1e-6,
) -> AudioValidationResult:
    """Validate decoded 1D mono waveform integrity and duration bounds."""
    reasons: list[str] = []

    if sample_rate <= 0:
        reasons.append("invalid_sample_rate")
    elif expected_sr is not None and sample_rate != expected_sr:
        reasons.append(f"unexpected_sample_rate:{sample_rate}")

    if np is not None and isinstance(samples, np.ndarray):
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim != 1:
            reasons.append(f"not_mono_1d:ndim={arr.ndim}")
            arr = arr.reshape(-1)
        num_samples = int(arr.size)
        if num_samples == 0:
            reasons.append("empty_audio")
            return AudioValidationResult(False, tuple(reasons), 0.0, sample_rate, 0, 0.0, 0.0)
        if not bool(np.all(np.isfinite(arr))):
            reasons.append("non_finite_samples")
            finite = arr[np.isfinite(arr)]
            peak_abs = float(np.max(np.abs(finite))) if finite.size else 0.0
            rms = float(np.sqrt(np.mean(np.square(finite)))) if finite.size else 0.0
        else:
            peak_abs = float(np.max(np.abs(arr)))
            rms = float(np.sqrt(np.mean(np.square(arr))))
    else:
        vals = _to_float_list(samples)
        num_samples = len(vals)
        if num_samples == 0:
            reasons.append("empty_audio")
            return AudioValidationResult(False, tuple(reasons), 0.0, sample_rate, 0, 0.0, 0.0)
        has_non_finite = any(not math.isfinite(v) for v in vals)
        finite_vals = [v for v in vals if math.isfinite(v)]
        if has_non_finite:
            reasons.append("non_finite_samples")
        peak_abs = max((abs(v) for v in finite_vals), default=0.0)
        rms = (
            math.sqrt(sum(v * v for v in finite_vals) / len(finite_vals))
            if finite_vals
            else 0.0
        )

    duration_s = (num_samples / float(sample_rate)) if sample_rate > 0 else 0.0
    if peak_abs <= silence_peak_threshold:
        reasons.append("silent_or_zero_audio")
    if duration_s < min_duration_s:
        reasons.append(f"too_short:{duration_s:.3f}s")
    if duration_s > max_duration_s:
        reasons.append(f"too_long:{duration_s:.3f}s")

    return AudioValidationResult(
        is_valid=(len(reasons) == 0),
        reasons=tuple(reasons),
        duration_s=duration_s,
        sample_rate=sample_rate,
        num_samples=num_samples,
        peak_abs=peak_abs,
        rms=rms,
    )


def canonical_waveform_sha256(samples: Any, sample_rate: int = 16000) -> str:
    """Compute SHA-256 over canonical little-endian float32 mono waveform bytes.

    Normalizes `-0.0` to `+0.0` and binds `sample_rate` + `num_samples` into the
    digest so identical decoded audio with different container headers collides
    deterministically.
    """
    if np is not None and isinstance(samples, np.ndarray):
        arr = np.asarray(samples, dtype="<f4")
        if arr.ndim != 1:
            arr = to_mono(arr).astype("<f4", copy=False)
        arr = np.where(arr == 0.0, np.float32(0.0), arr).astype("<f4", copy=False)
        raw_bytes = arr.tobytes()
        num_samples = int(arr.size)
    else:
        vals = _to_float_list(samples)
        norm_vals = [0.0 if v == 0.0 else v for v in vals]
        num_samples = len(norm_vals)
        raw_bytes = struct.pack(f"<{num_samples}f", *norm_vals) if num_samples else b""

    hasher = hashlib.sha256()
    hasher.update(struct.pack("<II", int(sample_rate), num_samples))
    hasher.update(raw_bytes)
    return hasher.hexdigest()


def quantile_summary(values: Sequence[float]) -> dict[str, float]:
    """Compute deterministic distribution summary (min, p50, mean, p95, max)."""
    if not values:
        return {"min": 0.0, "p50": 0.0, "mean": 0.0, "p95": 0.0, "max": 0.0}
    s = sorted(float(v) for v in values)
    n = len(s)

    def _pct(p: float) -> float:
        idx = (n - 1) * p
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return s[lo]
        return s[lo] + (s[hi] - s[lo]) * (idx - lo)

    return {
        "min": round(s[0], 4),
        "p50": round(_pct(0.50), 4),
        "mean": round(sum(s) / n, 4),
        "p95": round(_pct(0.95), 4),
        "max": round(s[-1], 4),
    }


def chunk_waveform(
    samples: Any,
    sample_rate: int = 16000,
    chunk_duration_s: float = 30.0,
) -> list[Any]:
    """Split a 1D waveform into deterministic non-overlapping chunks."""
    if sample_rate <= 0 or chunk_duration_s <= 0:
        raise ValueError(f"Invalid chunking params: sr={sample_rate}, chunk_s={chunk_duration_s}")
    chunk_len = int(round(sample_rate * chunk_duration_s))
    n = len(samples)
    if n == 0:
        return []
    return [samples[s : s + chunk_len] for s in range(0, n, chunk_len)]
