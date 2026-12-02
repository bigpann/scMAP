"""Heatmap with optional Euclidean + Ward hierarchical clustering and dendrograms."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import pdist

__all__ = ["plot_heatmap"]


def _format_label(value) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _linkage_and_order(
    data: np.ndarray,
    *,
    method: str,
    metric: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (leaf order indices, linkage Z) for clustering rows of ``data``."""
    n = data.shape[0]
    if n < 2:
        return np.arange(n), None
    distances = pdist(data, metric=metric)
    if not np.all(np.isfinite(distances)):
        distances = np.nan_to_num(distances, nan=0.0, posinf=0.0, neginf=0.0)
    z = linkage(distances, method=method, optimal_ordering=False)
    return np.asarray(leaves_list(z)), z


def _series_to_rgb_matrix(series: pd.Series) -> tuple[np.ndarray, dict[str, tuple[float, float, float]], list[str]]:
    """Encode categorical ``series`` as an (n, 1, 3) RGB image and legend labels."""
    vals = series.astype("string").fillna("NA").to_numpy()
    uniq = pd.unique(vals)
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i % cmap.N)[:3] for i in range(len(uniq))]
    lut = {str(u): colors[i] for i, u in enumerate(uniq)}
    rgb = np.array([lut[str(v)] for v in vals], dtype=float)
    rgb = rgb.reshape(len(series), 1, 3)
    return rgb, {str(u): tuple(colors[i]) for i, u in enumerate(uniq)}, [str(u) for u in uniq]


def _rescale_dendrogram_leaf_axis(ax: plt.Axes, axis: str) -> None:
    """Map scipy dendrogram leaf coordinates (5, 15, ...) to image cells (0, 1, ...)."""
    coord = 0 if axis == "x" else 1
    for collection in ax.collections:
        if not hasattr(collection, "get_segments"):
            continue
        segments = []
        for segment in collection.get_segments():
            seg = np.asarray(segment, dtype=float).copy()
            seg[:, coord] = (seg[:, coord] - 5.0) / 10.0
            segments.append(seg)
        collection.set_segments(segments)


def _subsample_rows(
    matrix: pd.DataFrame,
    row_colors: pd.Series | None,
    max_rows: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Stratify by ``row_colors`` when present; otherwise uniform random rows."""
    n = len(matrix)
    if row_colors is None:
        pick = rng.choice(matrix.index.to_numpy(), size=max_rows, replace=False)
        return matrix.loc[pick], None

    picked: list = []
    used = 0
    groups = list(row_colors.groupby(row_colors, sort=False))
    for i, (_label, ser) in enumerate(groups):
        idx = ser.index
        if i == len(groups) - 1:
            k = max_rows - used
        else:
            k = int(round(max_rows * len(ser) / n))
        k = max(0, min(k, len(idx), max_rows - used))
        if k > 0:
            picked.extend(rng.choice(idx.to_numpy(), size=k, replace=False).tolist())
            used += k
    sub_ix = pd.Index(picked)
    return matrix.loc[sub_ix], row_colors.loc[sub_ix]


def plot_heatmap(
    matrix: pd.DataFrame,
    *,
    cluster_rows: bool = True,
    cluster_cols: bool = True,
    show_row_dendrogram: bool = False,
    show_col_dendrogram: bool = False,
    row_colors: pd.Series | None = None,
    col_colors: pd.Series | None = None,
    row_colors_title: str = "Group",
    col_colors_title: str = "Source",
    method: str = "ward",
    metric: str = "euclidean",
    vmin: float | None = -2.0,
    vmax: float | None = 2.0,
    cmap: str = "RdBu_r",
    show_row_labels: bool = True,
    show_col_labels: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    save: str | Path | None = None,
    dpi: int = 300,
    save_pad_inches: float = 0.2,
    max_rows: int | None = 3000,
    random_state: int | None = 0,
    show: bool = False,
) -> plt.Figure:
    """Plot ``matrix`` (rows = samples/groups/cells, cols = metabolites).

    The matrix is expected to already be z-score scaled (i.e. ``merged_scaled_*``)
    so ``vmin/vmax`` default to ``-2/2`` for symmetric coloring around 0.

    When ``show_row_dendrogram`` / ``show_col_dendrogram`` are True, draws a
    layout similar to common heatmap tools (row/column dendrograms from the
    same linkage as row/column ordering).

    ``row_colors`` should be a :class:`~pandas.Series` aligned with
    ``matrix.index`` (e.g. biological group per cell); shown as a narrow color
    strip beside the heatmap (after optional row dendrogram).
    ``col_colors`` is the same idea for columns (e.g. marker source group).

    When there are more rows than ``max_rows``, rows are subsampled (stratified
    by ``row_colors`` when provided) before clustering, and a warning is issued.
    """
    if matrix.empty:
        raise ValueError("Empty matrix passed to plot_heatmap.")

    if row_colors is not None:
        if not row_colors.index.equals(matrix.index):
            raise ValueError("row_colors.index must match matrix.index exactly.")
    if col_colors is not None:
        if not col_colors.index.equals(matrix.columns):
            raise ValueError("col_colors.index must match matrix.columns exactly.")
    if show_row_dendrogram and not cluster_rows:
        raise ValueError("show_row_dendrogram=True requires cluster_rows=True.")
    if show_col_dendrogram and not cluster_cols:
        raise ValueError("show_col_dendrogram=True requires cluster_cols=True.")

    if (
        max_rows is not None
        and row_colors is not None
        and max_rows < row_colors.nunique()
    ):
        raise ValueError(
            f"max_rows ({max_rows}) must be >= row_colors.nunique() ({row_colors.nunique()}) "
            "for stratified subsampling."
        )

    orig_n = len(matrix)
    subsampled = False
    if max_rows is not None and orig_n > max_rows:
        rng = np.random.default_rng(random_state)
        matrix, row_colors = _subsample_rows(matrix, row_colors, max_rows, rng)
        subsampled = True
        warnings.warn(
            f"Heatmap subsampled to {max_rows} rows (from {orig_n}); "
            "set max_rows=None to plot all rows (may be very slow / huge figure).",
            UserWarning,
            stacklevel=2,
        )

    plot_title = title
    if subsampled:
        plot_title = (
            f"{title} ({len(matrix)}/{orig_n} cells)" if title else f"{len(matrix)}/{orig_n} cells"
        )

    data = matrix.to_numpy(dtype=float)
    row_idx = np.arange(data.shape[0])
    col_idx = np.arange(data.shape[1])
    z_row: np.ndarray | None = None
    z_col: np.ndarray | None = None

    if cluster_rows:
        row_idx, z_row = _linkage_and_order(data, method=method, metric=metric)
    if cluster_cols:
        col_idx, z_col = _linkage_and_order(data.T, method=method, metric=metric)

    ordered = data[np.ix_(row_idx, col_idx)]
    row_labels = [str(matrix.index[i]) for i in row_idx]
    col_labels = [_format_label(matrix.columns[i]) for i in col_idx]

    fancy = (
        show_row_dendrogram
        or show_col_dendrogram
        or row_colors is not None
        or col_colors is not None
    )
    n_rows_plot = len(row_labels)
    n_cols_plot = len(col_labels)

    if figsize is None:
        width = max(7.0, min(22.0, 0.22 * n_cols_plot + 4.5))
        height_cap = 48.0 if fancy else 28.0
        height = max(4.5, min(height_cap, 0.18 * n_rows_plot + 3.5))
        if fancy:
            width += 1.2 if show_row_dendrogram else 0.0
            width += 0.35 if row_colors is not None else 0.0
            height += 0.65 if show_col_dendrogram else 0.0
            height += 0.35 if col_colors is not None else 0.0
        figsize = (width, height)

    if not fancy:
        fig, ax = plt.subplots(figsize=figsize)
        im = ax.imshow(ordered, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        if show_col_labels:
            ax.set_xticks(np.arange(len(col_labels)))
            ax.set_xticklabels(col_labels, rotation=90, fontsize=8)
        else:
            ax.set_xticks([])
        if show_row_labels:
            ax.set_yticks(np.arange(len(row_labels)))
            ax.set_yticklabels(row_labels, fontsize=8)
        else:
            ax.set_yticks([])
        if plot_title:
            ax.set_title(plot_title)
        cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
        cbar.ax.tick_params(labelsize=7)
        fig.tight_layout()
    else:
        wr0 = 0.14 if show_row_dendrogram else 0.001
        wr1 = 0.04 if row_colors is not None else 0.001
        hr0 = 0.12 if show_col_dendrogram else 0.001
        hr_cc = 0.05 if col_colors is not None else 0.001
        fig = plt.figure(figsize=figsize)
        gs = gridspec.GridSpec(
            3,
            4,
            figure=fig,
            width_ratios=[wr0, wr1, 1.0, 0.035],
            height_ratios=[hr0, hr_cc, 1.0],
            wspace=0.06,
            hspace=0.06,
        )
        ax_blank_tl = fig.add_subplot(gs[0, 0])
        ax_blank_tl.axis("off")
        ax_blank_tmid = fig.add_subplot(gs[0, 1])
        ax_blank_tmid.axis("off")
        ax_cd = fig.add_subplot(gs[0, 2])
        ax_blank_tr = fig.add_subplot(gs[0, 3])
        ax_blank_tr.axis("off")

        ax_blank_cl = fig.add_subplot(gs[1, 0])
        ax_blank_cl.axis("off")
        ax_blank_cm = fig.add_subplot(gs[1, 1])
        ax_blank_cm.axis("off")
        ax_cc = fig.add_subplot(gs[1, 2])
        ax_blank_cr = fig.add_subplot(gs[1, 3])
        ax_blank_cr.axis("off")

        ax_rd = fig.add_subplot(gs[2, 0])
        ax_rc = fig.add_subplot(gs[2, 1])
        ax_hm = fig.add_subplot(gs[2, 2])
        cax = fig.add_subplot(gs[2, 3])
        legend_proxy: list | None = None
        col_legend_proxy: list | None = None

        if not show_col_dendrogram:
            ax_cd.axis("off")
        elif z_col is not None:
            dendrogram(
                z_col,
                ax=ax_cd,
                orientation="top",
                no_labels=True,
                color_threshold=0,
                above_threshold_color="#333333",
            )
            _rescale_dendrogram_leaf_axis(ax_cd, "x")
            ax_cd.set_xticks([])
            ax_cd.set_yticks([])
            for s in ax_cd.spines.values():
                s.set_visible(False)
        else:
            ax_cd.axis("off")

        if not show_row_dendrogram:
            ax_rd.axis("off")
        elif z_row is not None:
            dendrogram(
                z_row,
                ax=ax_rd,
                orientation="left",
                no_labels=True,
                color_threshold=0,
                above_threshold_color="#333333",
            )
            _rescale_dendrogram_leaf_axis(ax_rd, "y")
            ax_rd.invert_yaxis()
            ax_rd.set_xticks([])
            ax_rd.set_yticks([])
            for s in ax_rd.spines.values():
                s.set_visible(False)
        else:
            ax_rd.axis("off")

        if row_colors is not None:
            rc_ordered = row_colors.iloc[row_idx]
            rgb, lut, _uniq = _series_to_rgb_matrix(rc_ordered)
            ax_rc.imshow(
                rgb,
                aspect="auto",
                interpolation="nearest",
                extent=(-0.5, 0.5, len(rgb) - 0.5, -0.5),
            )
            ax_rc.set_xticks([])
            ax_rc.set_yticks([])
            for s in ax_rc.spines.values():
                s.set_visible(False)
            legend_proxy = [
                plt.Line2D([0], [0], marker="s", linestyle="", color=lut[k], markersize=8, label=k)
                for k in lut
            ]
        else:
            ax_rc.axis("off")

        if col_colors is not None:
            cc_ordered = col_colors.iloc[col_idx]
            rgb_c, lut_c, _ = _series_to_rgb_matrix(cc_ordered)
            rgb_c = np.transpose(rgb_c, (1, 0, 2))
            ax_cc.imshow(
                rgb_c,
                aspect="auto",
                interpolation="nearest",
                extent=(-0.5, rgb_c.shape[1] - 0.5, -0.5, 0.5),
            )
            ax_cc.set_xticks([])
            ax_cc.set_yticks([])
            for s in ax_cc.spines.values():
                s.set_visible(False)
            col_legend_proxy = [
                plt.Line2D([0], [0], marker="s", linestyle="", color=lut_c[k], markersize=8, label=k)
                for k in lut_c
            ]
        else:
            ax_cc.axis("off")

        im = ax_hm.imshow(
            ordered,
            aspect="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )
        if show_col_labels:
            ax_hm.set_xticks(np.arange(len(col_labels)))
            ax_hm.set_xticklabels(col_labels, rotation=90, fontsize=8)
        else:
            ax_hm.set_xticks([])
        if show_row_labels:
            ax_hm.set_yticks(np.arange(len(row_labels)))
            ax_hm.set_yticklabels(row_labels, fontsize=6)
        else:
            ax_hm.set_yticks([])
        fig.colorbar(im, cax=cax)
        cax.tick_params(labelsize=7)

        n_rows, n_cols = ordered.shape
        ax_hm.set_xlim(-0.5, n_cols - 0.5)
        ax_hm.set_ylim(n_rows - 0.5, -0.5)

        if show_row_dendrogram and z_row is not None:
            ax_rd.set_ylim(ax_hm.get_ylim())
        if row_colors is not None:
            ax_rc.set_ylim(ax_hm.get_ylim())
        if show_col_dendrogram and z_col is not None:
            ax_cd.set_xlim(ax_hm.get_xlim())
        if col_colors is not None:
            ax_cc.set_xlim(ax_hm.get_xlim())

        bottom_margin = 0.20 if show_col_labels else 0.11
        fig.subplots_adjust(left=0.05, right=0.99, top=0.91, bottom=bottom_margin)
        if plot_title:
            fig.suptitle(plot_title, fontsize=11, y=0.99)
        if legend_proxy is not None:
            fig.legend(
                handles=legend_proxy,
                loc="upper left",
                bbox_to_anchor=(0.02, 0.93),
                bbox_transform=fig.transFigure,
                borderaxespad=0.5,
                frameon=True,
                fontsize=8,
                title=row_colors_title,
                title_fontsize=9,
                framealpha=0.95,
            )
        if col_legend_proxy is not None:
            fig.legend(
                handles=col_legend_proxy,
                loc="upper right",
                bbox_to_anchor=(0.98, 0.93),
                bbox_transform=fig.transFigure,
                borderaxespad=0.5,
                frameon=True,
                fontsize=8,
                title=col_colors_title,
                title_fontsize=9,
                framealpha=0.95,
            )

    if save is not None:
        save = Path(save)
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=dpi, bbox_inches="tight", pad_inches=save_pad_inches)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
