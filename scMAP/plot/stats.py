"""Differential tests aligned with MetaboAnalyst's ``Volcano.Anal`` semantics.

- Fold change is computed on the **non-log** normalized matrix.
- p-values come from Welch's t-test on ``log2(x + half-min)`` (``test='t'``) or
  from Mann-Whitney U on the raw normalized values (``test='wilcoxon'``).
- Multiple-testing correction is Benjamini-Hochberg FDR.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "differential_test",
    "log_transform",
    "summarize_groups",
    "bh_fdr",
]


TestKind = Literal["t", "wilcoxon"]


def _half_min_positive(values: np.ndarray) -> float:
    """Half of the smallest strictly positive value (MetaboAnalyst convention)."""
    pos = values[values > 0]
    if pos.size == 0:
        return 1e-12
    return float(np.min(pos) / 2.0)


def log_transform(
    matrix: pd.DataFrame,
    base: float = 2.0,
    half_min: bool = True,
    epsilon: float | None = None,
) -> pd.DataFrame:
    """Log-transform a non-negative matrix with the standard half-min pseudo-count.

    ``epsilon`` overrides the offset when provided; otherwise ``half_min=True``
    uses ``min(pos)/2`` over the whole matrix.
    """
    values = matrix.to_numpy(dtype=float, copy=True)
    offset = epsilon if epsilon is not None else (_half_min_positive(values) if half_min else 0.0)
    if base == 2.0:
        logged = np.log2(values + offset)
    elif base == 10.0:
        logged = np.log10(values + offset)
    else:
        logged = np.log(values + offset) / np.log(base)
    return pd.DataFrame(logged, index=matrix.index, columns=matrix.columns)


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * n / (np.arange(1, n + 1))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty_like(adj)
    out[order] = adj
    return out


def _bh_fdr_from_logp(log_p_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg adjustment from log p-values.

    Returns
    -------
    (p_adj, neg_log10_p_adj)
        ``p_adj`` is floored to the smallest positive float to avoid underflow to 0.
        ``neg_log10_p_adj`` keeps the high-dynamic-range values from the log domain.
    """
    lp = np.asarray(log_p_values, dtype=float)
    n = lp.size
    if n == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)

    lp = np.where(np.isnan(lp), 0.0, lp)  # NaN p -> p=1 (log p = 0)
    order = np.argsort(lp)  # smaller p has more negative log p
    lp_sorted = lp[order]

    ranks = np.arange(1, n + 1, dtype=float)
    cand = lp_sorted + np.log(n / ranks)
    lp_adj_sorted = np.minimum.accumulate(cand[::-1])[::-1]
    lp_adj_sorted = np.minimum(lp_adj_sorted, 0.0)  # cap at p <= 1

    lp_adj = np.empty_like(lp_adj_sorted)
    lp_adj[order] = lp_adj_sorted

    tiny = np.nextafter(0.0, 1.0)
    lp_floor = np.log(tiny)
    p_adj = np.exp(np.maximum(lp_adj, lp_floor))
    neg_log10_p_adj = -lp_adj / np.log(10.0)
    return p_adj, neg_log10_p_adj


def _welch_t_test_with_logp(g1_log: np.ndarray, g2_log: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Welch t-test returning statistic, p-value and -log10(p) in a stable way."""
    n1 = np.sum(~np.isnan(g1_log), axis=0).astype(float)
    n2 = np.sum(~np.isnan(g2_log), axis=0).astype(float)
    mean1 = np.nanmean(g1_log, axis=0)
    mean2 = np.nanmean(g2_log, axis=0)
    var1 = np.nanvar(g1_log, axis=0, ddof=1)
    var2 = np.nanvar(g2_log, axis=0, ddof=1)

    se2 = var1 / n1 + var2 / n2
    stat_arr = (mean1 - mean2) / np.sqrt(se2)

    denom = (var1**2) / (n1**2 * (n1 - 1.0)) + (var2**2) / (n2**2 * (n2 - 1.0))
    df = (se2**2) / denom

    valid = (n1 > 1) & (n2 > 1) & np.isfinite(stat_arr) & np.isfinite(df) & (df > 0)
    logp = np.zeros_like(stat_arr, dtype=float)  # default p=1
    logp[valid] = np.log(2.0) + stats.t.logsf(np.abs(stat_arr[valid]), df[valid])

    tiny = np.nextafter(0.0, 1.0)
    lp_floor = np.log(tiny)
    p_arr = np.exp(np.maximum(logp, lp_floor))
    neg_log10_p = -logp / np.log(10.0)
    return stat_arr, p_arr, neg_log10_p


def summarize_groups(
    matrix: pd.DataFrame,
    cell_groups: pd.Series,
    agg: str = "mean",
) -> pd.DataFrame:
    """Aggregate ``matrix`` (cells x metabolites) by ``cell_groups`` row labels."""
    aligned = cell_groups.reindex(matrix.index)
    if aligned.isna().any():
        missing = aligned[aligned.isna()].index.tolist()[:5]
        raise ValueError(f"Missing group labels for cells like {missing}; check group_map.")
    grouped = matrix.groupby(aligned, observed=True)
    if agg == "mean":
        return grouped.mean()
    if agg == "median":
        return grouped.median()
    if agg == "sum":
        return grouped.sum()
    raise ValueError(f"Unsupported agg {agg!r}; expected mean/median/sum.")


def differential_test(
    values_g1: pd.DataFrame,
    values_g2: pd.DataFrame,
    test: TestKind = "t",
    pseudo_count: float | None = None,
) -> pd.DataFrame:
    """Per-feature differential statistics between two groups.

    Parameters
    ----------
    values_g1, values_g2 : DataFrame
        Cell- or sample-level matrices (same columns / metabolites) for the two groups.
    test : 't' | 'wilcoxon'
        - ``'t'``: Welch's t-test on ``log2(x + half-min)`` (recommended for cells).
        - ``'wilcoxon'``: Mann-Whitney U on the raw values (no log).
    pseudo_count : float | None
        Override the half-min offset used for the log transform and fold change.

    Returns
    -------
    DataFrame indexed by ``feature`` with columns:
        ``mean_g1, mean_g2, log2FC, stat, p_value, p_adj_BH, neg_log10_p, neg_log10_p_adj``.
    """
    if list(values_g1.columns) != list(values_g2.columns):
        raise ValueError("Both groups must share the same feature columns.")
    if values_g1.empty or values_g2.empty:
        raise ValueError("Cannot run differential test on empty group.")

    features = list(values_g1.columns)
    g1 = values_g1.to_numpy(dtype=float)
    g2 = values_g2.to_numpy(dtype=float)

    # FC on non-log values (MetaboAnalyst convention).
    pos_floor = pseudo_count if pseudo_count is not None else _half_min_positive(np.concatenate([g1.ravel(), g2.ravel()]))
    mean_g1 = np.nanmean(g1, axis=0)
    mean_g2 = np.nanmean(g2, axis=0)
    log2fc = np.log2(np.maximum(mean_g1, pos_floor) / np.maximum(mean_g2, pos_floor))

    if test == "t":
        offset = pos_floor
        g1_log = np.log2(g1 + offset)
        g2_log = np.log2(g2 + offset)
        stat_arr, p_arr, neg_log10_p = _welch_t_test_with_logp(g1_log, g2_log)
        logp_arr = -neg_log10_p * np.log(10.0)
        p_adj, neg_log10_p_adj = _bh_fdr_from_logp(logp_arr)
    elif test == "wilcoxon":
        stat_arr = np.empty(len(features))
        p_arr = np.empty(len(features))
        for j in range(len(features)):
            a = g1[:, j]
            b = g2[:, j]
            a = a[~np.isnan(a)]
            b = b[~np.isnan(b)]
            if a.size == 0 or b.size == 0 or (np.all(a == a[0]) and np.all(b == b[0]) and a[0] == b[0]):
                stat_arr[j] = np.nan
                p_arr[j] = 1.0
                continue
            try:
                u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            except ValueError:
                u, p = (np.nan, 1.0)
            stat_arr[j] = u
            p_arr[j] = p
        p_arr = np.where(np.isnan(p_arr), 1.0, p_arr)
        p_adj = bh_fdr(p_arr)
        neg_log10_p = -np.log10(np.clip(p_arr, np.nextafter(0.0, 1.0), 1.0))
        neg_log10_p_adj = -np.log10(np.clip(p_adj, np.nextafter(0.0, 1.0), 1.0))
    else:
        raise ValueError(f"test must be 't' or 'wilcoxon'; got {test!r}")

    stat_arr = np.asarray(stat_arr, dtype=float)
    p_arr = np.asarray(p_arr, dtype=float)
    p_arr = np.where(np.isnan(p_arr), 1.0, p_arr)

    out = pd.DataFrame(
        {
            "feature": features,
            "mean_g1": mean_g1,
            "mean_g2": mean_g2,
            "log2FC": log2fc,
            "stat": stat_arr,
            "p_value": p_arr,
            "p_adj_BH": p_adj,
        }
    )
    out["neg_log10_p"] = np.asarray(neg_log10_p, dtype=float)
    out["neg_log10_p_adj"] = np.asarray(neg_log10_p_adj, dtype=float)
    return out
