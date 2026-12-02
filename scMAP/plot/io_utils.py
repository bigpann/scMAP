"""Shared helpers for downstream plot IO."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

__all__ = ["snap_features_to_columns", "resolve_feature_column"]


def snap_features_to_columns(
    features: Sequence,
    columns: Sequence,
    *,
    tol: float = 1e-4,
) -> list:
    """Map requested m/z values to the nearest column label within ``tol``."""
    try:
        feat_vals = np.asarray(list(features), dtype=float)
        ref_vals = np.asarray(list(columns), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Features and matrix columns must be numeric m/z values.") from exc

    if ref_vals.size == 0:
        raise ValueError("Matrix has no feature columns.")

    order = np.argsort(ref_vals)
    ref_sorted = ref_vals[order]

    snapped = feat_vals.copy()
    idx = np.searchsorted(ref_sorted, feat_vals, side="left")

    left_ok = idx > 0
    right_ok = idx < ref_sorted.size
    left_idx = np.clip(idx - 1, 0, ref_sorted.size - 1)
    right_idx = np.clip(idx, 0, ref_sorted.size - 1)

    left_diff = np.abs(feat_vals - ref_sorted[left_idx])
    right_diff = np.abs(feat_vals - ref_sorted[right_idx])
    choose_right = right_diff < left_diff
    best_idx = np.where(choose_right, right_idx, left_idx)
    best_idx = np.where(~left_ok & right_ok, right_idx, best_idx)
    best_idx = np.where(left_ok & ~right_ok, left_idx, best_idx)

    best_val = ref_sorted[best_idx]
    best_diff = np.abs(feat_vals - best_val)
    missing = best_diff > float(tol)
    if missing.any():
        bad = feat_vals[missing]
        raise ValueError(
            f"No matrix column within tol={tol} for feature(s): {bad.tolist()[:5]}"
        )
    return best_val.tolist()


def resolve_feature_column(
    matrix: pd.DataFrame,
    feature: float | str,
    *,
    tol: float = 1e-4,
):
    """Return the column key in ``matrix`` that matches ``feature``."""
    return snap_features_to_columns([feature], matrix.columns, tol=tol)[0]
