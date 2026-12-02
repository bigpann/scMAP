"""Box-plot panel with within-cell statistical annotation."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .io_utils import resolve_feature_column

__all__ = [
    "plot_boxplot",
    "plot_feature_boxplot_by_files",
    "plot_feature_boxplot_from_dir",
    "plot_feature_boxplots_from_dir",
]


def _format_label(value) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _half_min_positive(values: np.ndarray) -> float:
    pos = values[values > 0]
    if pos.size == 0:
        return 1e-12
    return float(np.min(pos) / 2.0)


def _pairwise_pvalue(a: np.ndarray, b: np.ndarray, test: str) -> float:
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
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


def _significance_marker(p: float) -> str:
    if np.isnan(p):
        return "n/a"
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def _annotate_pairs(
    ax: plt.Axes,
    positions: Sequence[float],
    values_by_group: Sequence[np.ndarray],
    test: str,
) -> None:
    """Draw bracket + p-value for every group pair within the axis."""
    if len(positions) < 2:
        return
    ymax = max(
        (float(np.nanmax(v)) for v in values_by_group if v.size > 0 and np.isfinite(v).any()),
        default=0.0,
    )
    ymin = min(
        (float(np.nanmin(v)) for v in values_by_group if v.size > 0 and np.isfinite(v).any()),
        default=0.0,
    )
    span = max(ymax - ymin, 1e-9)
    step = span * 0.08
    base = ymax + step
    pair_idx = 0
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            p = _pairwise_pvalue(values_by_group[i], values_by_group[j], test=test)
            marker = _significance_marker(p)
            y = base + step * pair_idx
            ax.plot([positions[i], positions[i], positions[j], positions[j]],
                    [y, y + step * 0.2, y + step * 0.2, y],
                    color="black", linewidth=0.8)
            label = marker if marker in {"****", "***", "**", "*", "ns"} else "n/a"
            text = f"{label}\np={p:.2g}" if not np.isnan(p) else "n/a"
            ax.text((positions[i] + positions[j]) / 2.0, y + step * 0.25, text,
                    ha="center", va="bottom", fontsize=7)
            pair_idx += 1
    ax.set_ylim(top=base + step * (pair_idx + 1.5))


def plot_boxplot(
    matrix: pd.DataFrame,
    cell_groups: pd.Series,
    features: Iterable,
    *,
    group_order: Sequence[str] | None = None,
    test: str = "wilcoxon",
    log10: bool = True,
    pseudo_count: float | None = None,
    ncols: int = 3,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    save: str | Path | None = None,
    dpi: int = 200,
    show: bool = False,
) -> plt.Figure:
    """Box-plot panel: one subplot per metabolite, boxes per group.

    ``matrix`` is cells x metabolites on the *normalized* scale (i.e. before scaling);
    set ``log10=True`` to compress the long tail for visualization only.
    """
    features = list(features)
    if not features:
        raise ValueError("`features` is empty.")
    missing = [f for f in features if f not in matrix.columns]
    if missing:
        raise ValueError(
            f"{len(missing)} features not in matrix columns; e.g. {missing[:3]}. "
            "If column dtype is float, pass floats (not strings)."
        )

    aligned_groups = cell_groups.reindex(matrix.index)
    if aligned_groups.isna().any():
        raise ValueError("cell_groups missing labels for some matrix rows.")

    sub = matrix[features].copy()
    offset = pseudo_count if pseudo_count is not None else _half_min_positive(sub.to_numpy(dtype=float))
    if log10:
        plot_values = np.log10(sub.to_numpy(dtype=float) + offset)
    else:
        plot_values = sub.to_numpy(dtype=float)
    sub_arr = pd.DataFrame(plot_values, index=sub.index, columns=sub.columns)

    groups = group_order if group_order is not None else sorted(aligned_groups.unique())
    color_cycle = plt.get_cmap("tab10").colors
    group_colors = {g: color_cycle[i % len(color_cycle)] for i, g in enumerate(groups)}

    n = len(features)
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    if figsize is None:
        figsize = (4.0 * ncols, 4.0 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)

    for k, feature in enumerate(features):
        ax = axes[k // ncols][k % ncols]
        values_by_group = []
        positions = []
        for i, g in enumerate(groups):
            mask = (aligned_groups == g).to_numpy()
            vals = sub_arr.loc[mask, feature].to_numpy(dtype=float)
            values_by_group.append(vals)
            positions.append(i + 1)

        bp = ax.boxplot(values_by_group, positions=positions, widths=0.55,
                        patch_artist=True, showfliers=False)
        for patch, g in zip(bp["boxes"], groups):
            patch.set_facecolor(group_colors[g])
            patch.set_alpha(0.55)
            patch.set_edgecolor("black")
        for median in bp["medians"]:
            median.set_color("black")

        for i, (g, vals) in enumerate(zip(groups, values_by_group)):
            if vals.size == 0:
                continue
            jitter = np.random.default_rng(0).uniform(-0.12, 0.12, size=vals.size)
            ax.scatter(np.full_like(jitter, i + 1) + jitter, vals,
                       s=6, color=group_colors[g], alpha=0.55, linewidths=0)

        ax.set_xticks(positions)
        ax.set_xticklabels(groups, rotation=0, fontsize=8)
        ax.set_title(_format_label(feature), fontsize=9)
        ylabel = "log10(norm + half-min)" if log10 else "norm intensity"
        ax.set_ylabel(ylabel, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        _annotate_pairs(ax, positions, values_by_group, test=test)

    # Hide unused axes.
    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
    else:
        fig.tight_layout()

    if save is not None:
        save = Path(save)
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_feature_boxplot_by_files(
    per_file_norm: dict[str, pd.DataFrame],
    file_names: Sequence[str],
    feature: float | str,
    *,
    feature_tol: float = 1e-4,
    log10: bool = True,
    test: str = "wilcoxon",
    drop_zeros: bool = True,
    detection_threshold: float = 0.0,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    save: str | Path | None = None,
    dpi: int = 200,
    show: bool = False,
    annotate_pvalues: bool = True,
) -> plt.Figure:
    """Box plot of cell-level intensities for one metabolite across selected files.

    By default zeros (non-detects) are omitted from the box and points; each
    tick is annotated with detection rate ``n_detected / n_cells``.
    Set ``annotate_pvalues=False`` to omit pairwise brackets (cleaner when many groups).
    """
    if not file_names:
        raise ValueError("`file_names` is empty.")

    missing_files = [f for f in file_names if f not in per_file_norm]
    if missing_files:
        raise ValueError(
            f"File(s) not in per_file_norm: {missing_files}. "
            f"Available: {sorted(per_file_norm)}"
        )

    sample_df = next(iter(per_file_norm.values()))
    col = resolve_feature_column(sample_df, feature, tol=feature_tol)

    values_by_file: list[np.ndarray] = []
    labels: list[str] = []
    for file_name in file_names:
        df = per_file_norm[file_name]
        if col not in df.columns:
            col = resolve_feature_column(df, feature, tol=feature_tol)
        vals = df[col].to_numpy(dtype=float)
        vals = vals[~np.isnan(vals)]
        n_total = int(vals.size)
        detected = vals > float(detection_threshold)
        n_detected = int(detected.sum())
        prevalence = (n_detected / n_total) if n_total else 0.0
        if drop_zeros:
            vals = vals[detected]
        values_by_file.append(vals)
        labels.append(f"{file_name}\n{prevalence:.0%} ({n_detected}/{n_total})")

    stacked = np.concatenate(values_by_file) if values_by_file else np.array([])
    offset = _half_min_positive(stacked)
    if log10:
        plot_values = [np.log10(v + offset) if v.size else v for v in values_by_file]
        ylabel = "log10(norm + half-min)"
    else:
        plot_values = values_by_file
        ylabel = "norm intensity (detected cells)" if drop_zeros else "norm intensity"

    if figsize is None:
        figsize = (max(4.0, 0.8 * len(file_names) + 2.0), 5.0)
    fig, ax = plt.subplots(figsize=figsize)
    positions = list(range(1, len(file_names) + 1))
    color_cycle = plt.get_cmap("tab10").colors
    box_data = [v if v.size else np.array([np.nan]) for v in plot_values]

    bp = ax.boxplot(
        box_data,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
    )
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(color_cycle[i % len(color_cycle)])
        patch.set_alpha(0.55)
        patch.set_edgecolor("black")
    for median in bp["medians"]:
        median.set_color("black")

    rng = np.random.default_rng(0)
    for i, vals in enumerate(plot_values):
        if vals.size == 0:
            continue
        jitter = rng.uniform(-0.12, 0.12, size=vals.size)
        ax.scatter(
            np.full_like(jitter, i + 1) + jitter,
            vals,
            s=8,
            color=color_cycle[i % len(color_cycle)],
            alpha=0.55,
            linewidths=0,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=9)
    feat_label = _format_label(col)
    default_title = f"m/z {feat_label} across files"
    if drop_zeros:
        default_title += " (zeros dropped)"
    ax.set_title(title or default_title)
    ax.spines[["top", "right"]].set_visible(False)
    if annotate_pvalues:
        _annotate_pairs(ax, positions, plot_values, test=test)
    fig.tight_layout()

    if save is not None:
        save = Path(save)
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_feature_boxplot_from_dir(
    norm_dir: str | Path,
    file_names: Sequence[str],
    feature: float | str,
    *,
    norm: str | None = None,
    feature_tol: float = 1e-4,
    log10: bool = True,
    test: str = "wilcoxon",
    drop_zeros: bool = True,
    detection_threshold: float = 0.0,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    save: str | Path | None = None,
    dpi: int = 200,
    show: bool = True,
    annotate_pvalues: bool = True,
) -> plt.Figure:
    """Load selected scMAP_test per-file matrices and box-plot one metabolite.

    ``norm_dir`` may be scMAP_test ``output_dir`` (pass ``norm='tic'|'anchor'|'gmean'``)
    or ``normalized_only/tic|anchor|gmean``. ``feature`` is an m/z value such as
    ``544.3398``; columns are matched within ``feature_tol``.
    """
    from .io import load_selected_per_file_norm

    per_file_norm = load_selected_per_file_norm(norm_dir, file_names, norm=norm)
    return plot_feature_boxplot_by_files(
        per_file_norm,
        file_names,
        feature,
        feature_tol=feature_tol,
        log10=log10,
        test=test,
        drop_zeros=drop_zeros,
        detection_threshold=detection_threshold,
        figsize=figsize,
        title=title,
        save=save,
        dpi=dpi,
        show=show,
        annotate_pvalues=annotate_pvalues,
    )


def _as_feature_list(features: float | str | Sequence[float | str]) -> list:
    if isinstance(features, (int, float, str, np.floating, np.integer)):
        return [features]
    return list(features)


def plot_feature_boxplots_from_dir(
    norm_dir: str | Path,
    file_names: Sequence[str],
    features: float | str | Sequence[float | str],
    *,
    norm: str | None = None,
    feature_tol: float = 1e-4,
    log10: bool = True,
    test: str = "wilcoxon",
    drop_zeros: bool = True,
    detection_threshold: float = 0.0,
    figsize: tuple[float, float] | None = None,
    save_dir: str | Path | None = None,
    save_prefix: str = "feature_boxplot",
    dpi: int = 200,
    show: bool = True,
) -> list[plt.Figure]:
    """One box plot per metabolite; matrices are loaded once.

    ``features`` may be a single m/z or a list such as ``[810.6007, 760.5830]``.
    Each metabolite is saved twice when ``save_dir`` is set:
    ``{save_prefix}_{mz}_{norm}_pval.svg`` (pairwise p-values) and
    ``{save_prefix}_{mz}_{norm}_nopval.svg`` (boxes only).
    """
    from .io import infer_norm_tag_from_path, load_selected_per_file_norm, resolve_norm_dir

    feature_list = _as_feature_list(features)
    if not feature_list:
        raise ValueError("`features` is empty.")

    resolved = resolve_norm_dir(norm_dir, norm=norm)
    norm_tag = infer_norm_tag_from_path(resolved)
    per_file_norm = load_selected_per_file_norm(resolved, file_names, norm=norm_tag)

    figs: list[plt.Figure] = []
    for feature in feature_list:
        feat_tag = str(feature).replace(".", "p")
        for suffix, annotate in (("pval", True), ("nopval", False)):
            save = None
            if save_dir is not None:
                save = Path(save_dir) / f"{save_prefix}_{feat_tag}_{norm_tag}_{suffix}.svg"
            fig = plot_feature_boxplot_by_files(
                per_file_norm,
                file_names,
                feature,
                feature_tol=feature_tol,
                log10=log10,
                test=test,
                drop_zeros=drop_zeros,
                detection_threshold=detection_threshold,
                figsize=figsize,
                save=save,
                dpi=dpi,
                show=show,
                annotate_pvalues=annotate,
            )
            figs.append(fig)
            if save is not None:
                print(f"Saved: {save}")
    return figs
