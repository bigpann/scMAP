"""Heatmap of selected markers aggregated by cluster."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from scMAP.method.pipeline_utils import resolve_mz_column
from scMAP.plot.heatmap import plot_heatmap
from scMAP.plot.stats import log_transform, summarize_groups

from .data import AnalysisData

__all__ = ["plot_marker_cluster_heatmap"]


def _cluster_sort_key(cid: str) -> tuple:
    try:
        return (0, int(cid))
    except (TypeError, ValueError):
        return (1, str(cid))


def _resolve_features(columns, features: Sequence, tol: float = 1e-4) -> list:
    resolved: list = []
    for feat in features:
        try:
            resolved.append(resolve_mz_column(columns, float(feat), tol=tol))
        except (TypeError, ValueError):
            if feat not in columns:
                raise ValueError(f"Feature {feat!r} not found in the expression matrix.")
            resolved.append(feat)
    return list(dict.fromkeys(resolved))


def _zscore_columns(matrix: pd.DataFrame) -> pd.DataFrame:
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0, ddof=0).replace(0, np.nan)
    out = (matrix - mean) / std
    return out.fillna(0.0)


def _marker_source_series(
    columns,
    marker_top: pd.DataFrame,
    *,
    tol: float = 1e-4,
) -> pd.Series:
    """Map heatmap columns to source group names from ``marker_top``."""
    if "feature" not in marker_top.columns or "group" not in marker_top.columns:
        raise ValueError("marker_top must have columns 'feature' and 'group'.")
    sources: dict = {}
    for feat, grp in zip(marker_top["feature"], marker_top["group"], strict=False):
        try:
            col = resolve_mz_column(columns, float(feat), tol=tol)
        except (TypeError, ValueError):
            col = feat if feat in columns else None
        if col is None:
            continue
        name = str(grp)
        bucket = sources.setdefault(col, [])
        if name not in bucket:
            bucket.append(name)
    labels = [";".join(sources[c]) if c in sources else "NA" for c in columns]
    return pd.Series(labels, index=columns, name="source")


def plot_marker_cluster_heatmap(
    data: AnalysisData,
    groups: Sequence[str],
    features: Sequence,
    cluster_labels: pd.Series,
    clusters: Sequence[str] | None = None,
    marker_top: pd.DataFrame | None = None,
    *,
    aggregate: str = "mean",
    log2: bool = True,
    zscore: bool = True,
    cluster_rows: bool = False,
    cluster_cols: bool = False,
    title: str | None = None,
    save: str | Path | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "RdBu_r",
    figsize: tuple[float, float] | None = None,
    dpi: int = 300,
):
    """Plot markers in clusters produced inside ``groups``.

    ``cluster_labels`` should come from ``cluster_within_groups`` on the same groups.
    ``clusters`` selects which of those local cluster ids to draw (default: all).
    """
    if not features:
        raise ValueError("features is empty; run find_group_markers() first.")
    expr, _, _ = data.subset(groups)
    labels = cluster_labels.reindex(expr.index)
    missing = int(labels.isna().sum())
    if missing:
        raise ValueError(
            f"{missing} cells in groups {list(groups)} have no cluster_labels. "
            "Run cluster_within_groups() on the same groups first."
        )
    labels = labels.astype(str)
    available = sorted(
        {c for c in labels.unique() if c not in {"nan", "None", ""}},
        key=_cluster_sort_key,
    )
    if clusters is None:
        wanted = available
    else:
        requested = [str(c) for c in clusters]
        if not requested:
            raise ValueError("clusters must be a non-empty list of cluster ids.")
        wanted = [c for c in requested if c in set(available)]
        if not wanted:
            raise ValueError(
                f"No requested clusters remain in groups {list(groups)}. "
                f"Available: {available}"
            )
    mask = labels.isin(wanted)
    cols = _resolve_features(expr.columns, features)
    sub = expr.loc[mask, cols]
    cluster_labels = labels.loc[mask]
    if sub.empty:
        raise ValueError("No cells left after selecting groups/clusters.")

    if log2:
        sub = log_transform(sub, base=2.0, half_min=True)

    clustered = summarize_groups(sub, cluster_labels, agg=aggregate)
    order = [c for c in wanted if c in set(clustered.index.astype(str))]
    clustered = clustered.loc[order]
    clustered.index = clustered.index.astype(str)
    clustered.index.name = "cluster"

    col_colors = None
    if marker_top is not None:
        col_colors = _marker_source_series(clustered.columns, marker_top)
        rank = {str(g): i for i, g in enumerate(groups)}
        col_order = sorted(
            clustered.columns,
            key=lambda c: (rank.get(str(col_colors.loc[c]).split(";")[0], 999), list(clustered.columns).index(c)),
        )
        clustered = clustered.loc[:, col_order]
        col_colors = col_colors.loc[clustered.columns]

    if zscore:
        if clustered.shape[0] < 2:
            raise ValueError("Need at least 2 clusters to z-score markers across clusters.")
        clustered = _zscore_columns(clustered)
        if vmin is None:
            vmin = -2.0
        if vmax is None:
            vmax = 2.0
        if col_colors is not None:
            col_colors = col_colors.loc[clustered.columns]

    return plot_heatmap(
        clustered,
        cluster_rows=cluster_rows,
        cluster_cols=cluster_cols,
        show_row_dendrogram=False,
        show_col_dendrogram=cluster_cols,
        col_colors=col_colors,
        col_colors_title="Group",
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        show_row_labels=True,
        show_col_labels=True,
        title=title
        or (
            f"markers by cluster "
            f"({', '.join(str(g) for g in groups)} | {', '.join(wanted)})"
        ),
        figsize=figsize,
        save=save,
        dpi=dpi,
        show=True,
    )
