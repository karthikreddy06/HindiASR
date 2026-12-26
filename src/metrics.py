"""Deterministic WER and CER computation with exact edit counts.

Implements corpus-level Levenshtein alignment directly (stdlib-only) so metrics
can be unit-tested on CPU without requiring `jiwer`, and supports optional
cross-checking against `jiwer` on Kaggle.

Convention note:
- CER includes whitespace characters between words (matching `jiwer.cer`).
- Both functions return percentage values in `[0, +inf)` (where 0.0 is perfect).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

from src.normalization import normalize_for_eval


@dataclass(frozen=True)
class EditCounts:
    """Corpus-level Levenshtein alignment counts."""

    substitutions: int
    deletions: int
    insertions: int
    hits: int
    ref_len: int

    @property
    def error_rate_pct(self) -> float:
        if self.ref_len == 0:
            return 0.0 if (self.substitutions + self.deletions + self.insertions) == 0 else 100.0
        return ((self.substitutions + self.deletions + self.insertions) / self.ref_len) * 100.0


def _align_counts(ref: Sequence[str], hyp: Sequence[str]) -> tuple[int, int, int, int]:
    """Return `(substitutions, deletions, insertions, hits)` between sequences."""
    n = len(ref)
    m = len(hyp)
    # dp[i][j] = (total_cost, subs, dels, ins)
    dp: list[list[tuple[int, int, int, int]]] = [
        [(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)
    ]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)

    for i in range(1, n + 1):
        r_tok = ref[i - 1]
        row = dp[i]
        prev_row = dp[i - 1]
        for j in range(1, m + 1):
            h_tok = hyp[j - 1]
            if r_tok == h_tok:
                row[j] = prev_row[j - 1]
            else:
                sc, ss, sd, si = prev_row[j - 1]
                sub_cand = (sc + 1, ss + 1, sd, si)
                dc, ds, dd, di = prev_row[j]
                del_cand = (dc + 1, ds, dd + 1, di)
                ic, is_, id_, ii = row[j - 1]
                ins_cand = (ic + 1, is_, id_, ii + 1)
                row[j] = min(sub_cand, del_cand, ins_cand, key=lambda x: x[0])

    _, subs, dels, ins = dp[n][m]
    hits = n - subs - dels
    return subs, dels, ins, hits


def compute_wer_counts(references: Sequence[str], hypotheses: Sequence[str]) -> EditCounts:
    """Compute corpus-level WER edit counts over whitespace-delimited words."""
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Reference and hypothesis counts differ: {len(references)} vs {len(hypotheses)}"
        )
    tot_s = tot_d = tot_i = tot_h = tot_n = 0
    for ref, hyp in zip(references, hypotheses):
        r_words = ref.split()
        h_words = hyp.split()
        s, d, i, h = _align_counts(r_words, h_words)
        tot_s += s
        tot_d += d
        tot_i += i
        tot_h += h
        tot_n += len(r_words)
    return EditCounts(tot_s, tot_d, tot_i, tot_h, tot_n)


def compute_cer_counts(references: Sequence[str], hypotheses: Sequence[str]) -> EditCounts:
    """Compute corpus-level CER edit counts over Unicode code points (incl. spaces)."""
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Reference and hypothesis counts differ: {len(references)} vs {len(hypotheses)}"
        )
    tot_s = tot_d = tot_i = tot_h = tot_n = 0
    for ref, hyp in zip(references, hypotheses):
        r_chars = list(ref)
        h_chars = list(hyp)
        s, d, i, h = _align_counts(r_chars, h_chars)
        tot_s += s
        tot_d += d
        tot_i += i
        tot_h += h
        tot_n += len(r_chars)
    return EditCounts(tot_s, tot_d, tot_i, tot_h, tot_n)


def compute_error_reduction(baseline_err: float, finetuned_err: float) -> dict[str, float]:
    """Return absolute (pp) and relative (%) error reduction."""
    abs_red = baseline_err - finetuned_err
    rel_red = (abs_red / baseline_err * 100.0) if baseline_err > 0 else 0.0
    return {
        "absolute_reduction_pp": round(abs_red, 4),
        "relative_reduction_pct": round(rel_red, 4),
    }


def evaluate_predictions(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> dict[str, dict[str, float | int]]:
    """Compute both primary normalized and secondary raw WER/CER."""
    raw_refs = [str(r).strip() for r in references]
    raw_hyps = [str(h).strip() for h in hypotheses]
    norm_refs = [normalize_for_eval(r) for r in raw_refs]
    norm_hyps = [normalize_for_eval(h) for h in raw_hyps]

    raw_wer = compute_wer_counts(raw_refs, raw_hyps)
    raw_cer = compute_cer_counts(raw_refs, raw_hyps)
    norm_wer = compute_wer_counts(norm_refs, norm_hyps)
    norm_cer = compute_cer_counts(norm_refs, norm_hyps)

    def _pack(ec: EditCounts) -> dict[str, float | int]:
        return {
            "error_rate_pct": round(ec.error_rate_pct, 4),
            "substitutions": ec.substitutions,
            "deletions": ec.deletions,
            "insertions": ec.insertions,
            "hits": ec.hits,
            "ref_len": ec.ref_len,
        }

    return {
        "normalized_wer": _pack(norm_wer),
        "normalized_cer": _pack(norm_cer),
        "raw_wer": _pack(raw_wer),
        "raw_cer": _pack(raw_cer),
    }


def paired_bootstrap_ci(
    references: Sequence[str],
    base_hypotheses: Sequence[str],
    ft_hypotheses: Sequence[str],
    char_level: bool = False,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Paired bootstrap 95% CI on error-rate reduction (baseline - finetuned, pp).

    Resamples utterance indices with replacement and computes exact corpus-level
    edit-rate differences from precomputed per-utterance `(errors, ref_len)`.
    """
    n = len(references)
    if not (n == len(base_hypotheses) == len(ft_hypotheses)):
        raise ValueError("references, base_hypotheses, and ft_hypotheses must have equal length.")
    if n == 0:
        raise ValueError("Cannot run paired bootstrap on empty input.")

    base_errs: list[int] = []
    ft_errs: list[int] = []
    ref_lens: list[int] = []
    for ref, bh, fh in zip(references, base_hypotheses, ft_hypotheses):
        r_seq = list(ref) if char_level else ref.split()
        b_seq = list(bh) if char_level else bh.split()
        f_seq = list(fh) if char_level else fh.split()
        bs, bd, bi, _ = _align_counts(r_seq, b_seq)
        fs, fd, fi, _ = _align_counts(r_seq, f_seq)
        base_errs.append(bs + bd + bi)
        ft_errs.append(fs + fd + fi)
        ref_lens.append(len(r_seq))

    tot_r = sum(ref_lens)
    obs_base = (sum(base_errs) / tot_r * 100.0) if tot_r > 0 else 0.0
    obs_ft = (sum(ft_errs) / tot_r * 100.0) if tot_r > 0 else 0.0
    obs_diff = obs_base - obs_ft

    rng = random.Random(seed)
    diffs: list[float] = []
    non_positive = 0
    for _ in range(n_bootstrap):
        be = fe = rl = 0
        for _j in range(n):
            idx = rng.randrange(n)
            be += base_errs[idx]
            fe += ft_errs[idx]
            rl += ref_lens[idx]
        if rl == 0:
            d = 0.0
        else:
            d = ((be - fe) / rl) * 100.0
        diffs.append(d)
        if d <= 0.0:
            non_positive += 1

    diffs.sort()
    lo_idx = int(round(0.025 * (n_bootstrap - 1)))
    hi_idx = int(round(0.975 * (n_bootstrap - 1)))
    return {
        "n_samples": n,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "observed_diff_pp": round(obs_diff, 4),
        "ci95_low_pp": round(diffs[lo_idx], 4),
        "ci95_high_pp": round(diffs[hi_idx], 4),
        "p_value_one_sided_le_zero": round(non_positive / n_bootstrap, 6),
    }
