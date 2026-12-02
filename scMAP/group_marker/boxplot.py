"""Boxplot of metabolite intensity inside one cluster or a hand-drawn UMAP region."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from scMAP.method.pipeline_utils import resolve_mz_column
from scMAP.plot.boxplot import plot_boxplot

from .data import AnalysisData

__all__ = ["plot_cluster_pool_boxplot", "plot_lasso_pool_boxplot"]


def plot_cluster_pool_boxplot(
    data: AnalysisData,
    cluster_labels: pd.Series,
    cluster: str,
    pool_map: dict[str, Sequence[str]],
    features: Sequence,
    *,
    allowed_files: Sequence[str] | None = None,
    log10: bool = True,
    test: str = "wilcoxon",
    save: str | Path | None = None,
    dpi: int = 300,
):
    """Compare pooled file-groups inside one cluster for given m/z features.

    ``pool_map`` example: ``{"A": ["DAY0-2", "DAY0-3"], "B": ["DAY13-1", "DAY13-2"]}``.
    Cells must belong to ``cluster`` (from the previous subset clustering) and to
    a file listed in ``pool_map``. If ``allowed_files`` is given (typically
    ``heatmap_groups``), every pooled file must be in that list.
    """
    cid = str(cluster)
    if not pool_map:
        raise ValueError("pool_map is empty.")
    if not features:
        raise ValueError("features is empty.")

    file_to_pool: dict[str, str] = {}
    for pool_name, files in pool_map.items():
        if not files:
            raise ValueError(f"Pool {pool_name!r} has no files.")
        for fn in files:
            name = str(fn)
            if name in file_to_pool:
                raise ValueError(
                    f"File {name!r} is in both {file_to_pool[name]!r} and {pool_name!r}."
                )
            file_to_pool[name] = str(pool_name)

    pooled_files = list(file_to_pool)
    if allowed_files is not None:
        allowed = {str(f) for f in allowed_files}
        extra = [f for f in pooled_files if f not in allowed]
        if extra:
            raise ValueError(
                f"Pooled file(s) {extra} are not in allowed_files (heatmap_groups). "
                f"Allowed: {sorted(allowed)}"
            )

    labels = cluster_labels.astype(str)
    available = sorted({c for c in labels.unique() if c not in {"nan", "None", ""}})
    if cid not in set(available):
        raise ValueError(f"cluster {cid!r} not found. Available: {available}")

    file_vals = labels.index.get_level_values("File").astype(str)
    keep_mask = (labels == cid).to_numpy() & file_vals.isin(pooled_files)
    keep_index = labels.index[keep_mask]
    if len(keep_index) == 0:
        raise ValueError(
            f"No cells in cluster {cid} from pooled files {pooled_files}."
        )

    expr, _, _ = data.subset(pooled_files)
    expr = expr.loc[expr.index.intersection(keep_index)]
    pool_labels = pd.Series(
        expr.index.get_level_values("File").astype(str).map(file_to_pool),
        index=expr.index,
        name="pool",
    )
    empty = [p for p in pool_map if int((pool_labels == str(p)).sum()) == 0]
    if empty:
        raise ValueError(f"No cells in cluster {cid} for pool(s) {empty}.")

    cols = []
    skipped = []
    for feat in features:
        try:
            col = resolve_mz_column(expr.columns, float(feat))
        except (TypeError, ValueError):
            if feat in expr.columns:
                col = feat
            else:
                skipped.append(feat)
                continue
        if col not in cols:
            cols.append(col)
    if skipped:
        print(f"Skipping {len(skipped)} feature(s) not in the matrix: {skipped}")
    if not cols:
        raise ValueError("None of the requested features are in the expression matrix.")

    counts = pool_labels.value_counts()
    print(f"cluster {cid} cell counts by pool:")
    print(counts.reindex([str(p) for p in pool_map]).fillna(0).astype(int))

    plot_boxplot(
        matrix=expr.loc[:, cols],
        cell_groups=pool_labels,
        features=cols,
        group_order=[str(p) for p in pool_map],
        test=test,
        log10=log10,
        title=f"cluster {cid}",
        save=save,
        dpi=dpi,
        show=True,
    )


def _parse_direction(direction: str) -> tuple[str, str, bool]:
    text = str(direction).strip().replace(" ", "")
    if ">" in text:
        left, right = text.split(">", 1)
        higher = True
    elif "<" in text:
        left, right = text.split("<", 1)
        higher = False
    else:
        raise ValueError('direction must look like "A>B" or "A<B".')
    if not left or not right:
        raise ValueError('direction must look like "A>B" or "A<B".')
    return left, right, higher


def _pair_pvalue(a: np.ndarray, b: np.ndarray, test: str) -> float:
    if a.size < 2 or b.size < 2:
        return float("nan")
    try:
        if test == "wilcoxon":
            _, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        elif test == "t":
            _, p = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
        else:
            raise ValueError(f"test must be 't' or 'wilcoxon'; got {test!r}")
    except ValueError:
        return float("nan")
    return float(p)


def _filter_features_by_direction(
    expr: pd.DataFrame,
    pool_labels: pd.Series,
    cols: list,
    *,
    direction: str,
    test: str,
    alpha: float,
) -> list:
    left, right, higher = _parse_direction(direction)
    present = set(pool_labels.astype(str))
    missing = [name for name in (left, right) if name not in present]
    if missing:
        raise ValueError(
            f"direction {direction!r} names pool(s) {missing} "
            f"that have no cells. Pools: {sorted(present)}"
        )
    if not np.isfinite(alpha) or not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha!r}.")
    kept = []
    print(f"box direction {left}{'>' if higher else '<'}{right}, alpha={float(alpha):g}")
    for col in cols:
        a = expr.loc[pool_labels.astype(str) == left, col].to_numpy(dtype=float)
        b = expr.loc[pool_labels.astype(str) == right, col].to_numpy(dtype=float)
        a = a[np.isfinite(a)]
        b = b[np.isfinite(b)]
        med_a = float(np.median(a)) if a.size else float("nan")
        med_b = float(np.median(b)) if b.size else float("nan")
        p = _pair_pvalue(a, b, test)
        ordered = med_a > med_b if higher else med_a < med_b
        significant = np.isfinite(p) and p < float(alpha)
        if ordered and significant:
            kept.append(col)
            print(f"  keep {col}: median {left}={med_a:.4g} {right}={med_b:.4g} p={p:.3g}")
        else:
            why = "not significant" if ordered else "wrong direction"
            if not ordered and not significant:
                why = "wrong direction, not significant"
            print(f"  drop {col}: median {left}={med_a:.4g} {right}={med_b:.4g} p={p:.3g} ({why})")
    if not kept:
        raise ValueError(
            f"No features with {left} {'>' if higher else '<'} {right} and p < {alpha}."
        )
    return kept


def plot_lasso_pool_boxplot(
    data: AnalysisData,
    region_labels: pd.Series,
    pool_map: dict[str, Sequence[str]],
    features: Sequence,
    *,
    allowed_files: Sequence[str] | None = None,
    log10: bool = True,
    test: str = "wilcoxon",
    direction: str = "A>B",
    alpha: float = 0.05,
    save: str | Path | None = None,
    dpi: int = 300,
):
    """Compare pooled file-groups inside a hand-drawn UMAP region.

    ``direction`` is ``"A>B"`` or ``"A<B"`` (the two pool names). Only features
    whose median goes that way and whose two-sided test is below ``alpha`` are drawn.

    ``region_labels`` comes from ``label_umap_polygon`` / ``label_and_plot_lasso``:
    circled cells are labeled, cells outside are missing. No cluster id is used.
    ``pool_map`` example: ``{"A": ["DAY0-2", "DAY0-3"], "B": ["DAY13-1", "DAY13-2"]}``.
    If ``allowed_files`` is given (typically ``heatmap_groups``), every pooled file
    must be in that list.
    """
    if not pool_map:
        raise ValueError("pool_map is empty.")
    if not features:
        raise ValueError("features is empty.")
    if region_labels.notna().sum() == 0:
        raise ValueError("No cells inside the lasso.")

    file_to_pool: dict[str, str] = {}
    for pool_name, files in pool_map.items():
        if not files:
            raise ValueError(f"Pool {pool_name!r} has no files.")
        for fn in files:
            name = str(fn)
            if name in file_to_pool:
                raise ValueError(
                    f"File {name!r} is in both {file_to_pool[name]!r} and {pool_name!r}."
                )
            file_to_pool[name] = str(pool_name)

    pooled_files = list(file_to_pool)
    if allowed_files is not None:
        allowed = {str(f) for f in allowed_files}
        extra = [f for f in pooled_files if f not in allowed]
        if extra:
            raise ValueError(
                f"Pooled file(s) {extra} are not in allowed_files (heatmap_groups). "
                f"Allowed: {sorted(allowed)}"
            )

    file_vals = region_labels.index.get_level_values("File").astype(str)
    keep_mask = region_labels.notna().to_numpy() & file_vals.isin(pooled_files)
    keep_index = region_labels.index[keep_mask]
    if len(keep_index) == 0:
        raise ValueError(f"No circled cells from pooled files {pooled_files}.")

    expr, _, _ = data.subset(pooled_files)
    expr = expr.loc[expr.index.intersection(keep_index)]
    pool_labels = pd.Series(
        expr.index.get_level_values("File").astype(str).map(file_to_pool),
        index=expr.index,
        name="pool",
    )
    empty = [p for p in pool_map if int((pool_labels == str(p)).sum()) == 0]
    if empty:
        raise ValueError(f"No circled cells for pool(s) {empty}.")

    cols = []
    skipped = []
    for feat in features:
        try:
            col = resolve_mz_column(expr.columns, float(feat))
        except (TypeError, ValueError):
            if feat in expr.columns:
                col = feat
            else:
                skipped.append(feat)
                continue
        if col not in cols:
            cols.append(col)
    if skipped:
        print(f"Skipping {len(skipped)} feature(s) not in the matrix: {skipped}")
    if not cols:
        raise ValueError("None of the requested features are in the expression matrix.")

    counts = pool_labels.value_counts()
    print("lasso cell counts by pool:")
    print(counts.reindex([str(p) for p in pool_map]).fillna(0).astype(int))

    cols = _filter_features_by_direction(
        expr,
        pool_labels,
        cols,
        direction=direction,
        test=test,
        alpha=alpha,
    )
    plot_boxplot(
        matrix=expr.loc[:, cols],
        cell_groups=pool_labels,
        features=cols,
        group_order=[str(p) for p in pool_map],
        test=test,
        log10=log10,
        title="lasso",
        save=save,
        dpi=dpi,
        show=True,
    )
