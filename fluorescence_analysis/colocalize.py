"""Colocalization metrics: Pearson r, Manders M1/M2, overlap coefficient."""

import numpy as np
from scipy import stats


def _masked(ch: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    vec = ch[mask > 0] if mask is not None else ch.ravel()
    return vec.astype(float)


def pearson_r(ch1: np.ndarray, ch2: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Pearson correlation coefficient between two channels (optionally cell-masked)."""
    a, b = _masked(ch1, mask), _masked(ch2, mask)
    if len(a) < 2:
        return float("nan")
    r, _ = stats.pearsonr(a, b)
    return float(r)


def manders(
    ch1: np.ndarray, ch2: np.ndarray, mask: np.ndarray | None = None
) -> tuple[float, float]:
    """Manders' M1 and M2 split colocalization coefficients.

    M1 = fraction of ch1 signal that overlaps with ch2 above its mean.
    M2 = fraction of ch2 signal that overlaps with ch1 above its mean.
    """
    a, b = _masked(ch1, mask), _masked(ch2, mask)
    thresh_a, thresh_b = a.mean(), b.mean()
    coloc = (a > thresh_a) & (b > thresh_b)

    denom_m1 = a[a > thresh_a].sum()
    denom_m2 = b[b > thresh_b].sum()
    m1 = float(a[coloc].sum() / denom_m1) if denom_m1 > 0 else 0.0
    m2 = float(b[coloc].sum() / denom_m2) if denom_m2 > 0 else 0.0
    return m1, m2


def overlap_coefficient(
    ch1: np.ndarray, ch2: np.ndarray, mask: np.ndarray | None = None
) -> float:
    """Manders' overlap coefficient K = sum(A*B) / sqrt(sum(A^2) * sum(B^2))."""
    a, b = _masked(ch1, mask), _masked(ch2, mask)
    numerator = (a * b).sum()
    denominator = np.sqrt((a**2).sum() * (b**2).sum())
    return float(numerator / denominator) if denominator > 0 else 0.0


def analyze_colocalization(
    channels: dict,
    mask: np.ndarray | None,
    pairs: list[tuple[str, str]],
) -> list[dict]:
    """Compute all colocalization metrics for the given channel pairs.

    Args:
        channels: Mapping of channel name -> 2-D array.
        mask: Label array (> 0 = cell pixels) or None for whole-image analysis.
        pairs: List of (channel_name_1, channel_name_2) tuples.

    Returns:
        List of dicts with keys: channel_1, channel_2, pearson_r,
        manders_m1, manders_m2, overlap_k.
    """
    results = []
    for ch1_name, ch2_name in pairs:
        ch1 = channels[ch1_name]
        ch2 = channels[ch2_name]
        m1, m2 = manders(ch1, ch2, mask)
        results.append(
            {
                "channel_1": ch1_name,
                "channel_2": ch2_name,
                "pearson_r": pearson_r(ch1, ch2, mask),
                "manders_m1": m1,
                "manders_m2": m2,
                "overlap_k": overlap_coefficient(ch1, ch2, mask),
            }
        )
    return results
