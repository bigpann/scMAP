"""Group-vs-rest markers inside a selected group range."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from scMAP.plot.stats import differential_test

from .data import AnalysisData

__all__ = ["find_group_markers", "select_top_markers"]


def _detection_pct(cells: pd.DataFrame) -> pd.Series:
    if cells.shape[1] == 0:
        return pd.Series(dtype=float)
    arr = cells.to_numpy(dtype=float)
    finite = np.isfinite(arr)
    detected = (arr > 0) & finite
    denom = finite.sum(axis=0)
    num = detected.sum(axis=0)
    pct = np.where(denom > 0, num / denom, 0.0)
    return pd.Series(pct, index=cells.columns)


def _one_vs_rest(
    expr: pd.DataFrame,
    labels: pd.Series,
    ident: str,
    *,
    test: str,
    min_pct: float,
    logfc_threshold: float,
    only_pos: bool,
) -> pd.DataFrame:
    mask_id = labels == str(ident)
    mask_other = labels != str(ident)
    n1 = int(mask_id.sum())
    n2 = int(mask_other.sum())
    if n1 == 0 or n2 == 0:
        raise ValueError(f"Empty group for ident={ident!r} (n={n1}) vs rest (n={n2}).")
    g1 = expr.loc[mask_id]
    g2 = expr.loc[mask_other]
    de = differential_test(g1, g2, test=str(test).lower())
    de = de.set_index("feature")
    de["pct.1"] = _detection_pct(g1)
    de["pct.2"] = _detection_pct(g2)
    de = de.reset_index()
    if min_pct > 0:
        de = de.loc[(de["pct.1"] >= float(min_pct)) | (de["pct.2"] >= float(min_pct))]
    if float(logfc_threshold) > 0:
        de = de.loc[de["log2FC"].abs() >= float(logfc_threshold)]
    if only_pos:
        de = de.loc[de["log2FC"] > 0]
    de.insert(0, "group", str(ident))
    return de.reset_index(drop=True)


def select_top_markers(
    de_table: pd.DataFrame,
    n_markers: int,
) -> tuple[pd.DataFrame, list]:
    """Take top ``n_markers`` per group (already filtered)."""
    if int(n_markers) < 1:
        raise ValueError("n_markers must be >= 1")
    if de_table.empty:
        return de_table.copy(), []
    parts: list[pd.DataFrame] = []
    for group, sub in de_table.groupby("group", sort=False):
        work = sub.sort_values(["p_adj_BH", "log2FC"], ascending=[True, False])
        parts.append(work.head(int(n_markers)))
    top = pd.concat(parts, axis=0, ignore_index=True)
    features = list(dict.fromkeys(top["feature"].tolist()))
    return top, features


def find_group_markers(
    data: AnalysisData,
    groups: Sequence[str],
    *,
    n_markers: int = 10,
    test: str = "wilcoxon",
    min_pct: float = 0.0,
    logfc_threshold: float = 0.0,
    only_pos: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Find markers between groups inside ``groups`` (each group vs the rest).

    Returns ``(full_table, top_table, marker_list)``.
    ``n_markers`` is per group; ``marker_list`` is the union.
    """
    if len(groups) < 2:
        raise ValueError("Need at least 2 groups to find markers between groups.")
    expr, labels, _ = data.subset(groups)
    outs: list[pd.DataFrame] = []
    for ident in groups:
        outs.append(
            _one_vs_rest(
                expr,
                labels,
                str(ident),
                test=test,
                min_pct=min_pct,
                logfc_threshold=logfc_threshold,
                only_pos=only_pos,
            )
        )
    full = pd.concat(outs, axis=0, ignore_index=True)
    top, markers = select_top_markers(full, n_markers=n_markers)
    return full, top, markers
