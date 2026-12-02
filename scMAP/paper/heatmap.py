"""Cell heatmap for paper figures.

Reads the per-file normalized matrices written by ``scMAP_test``. Metabolites
are rows and cells are columns, scaled per metabolite, drawn small enough that
the figure shows group trends rather than individual cells.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import pdist

from scMAP.plot.io import load_merged_norm, load_selected_per_file_norm
from scMAP.plot.stats import log_transform

__all__ = ["plot_grouped_cell_heatmap"]


def _resolve_features(features, columns: pd.Index, tol: float) -> list:
    cols = np.asarray([float(c) for c in columns], dtype=float)
    resolved = []
    missing = []
    for feat in features:
        target = float(feat)
        dist = np.abs(cols - target)
        nearest = int(np.argmin(dist))
        if dist[nearest] > tol:
            neighbors = cols[np.argsort(dist)[:3]]
            missing.append(f"{feat} (nearest {', '.join(f'{v:.4f}' for v in neighbors)})")
        else:
            resolved.append(columns[nearest])
    if missing:
        raise ValueError(
            "Feature m/z not found within "
            f"tol={tol}: {missing}. Pass values that match the matrix column headers."
        )
    ordered = []
    seen = set()
    for col in resolved:
        if col in seen:
            continue
        seen.add(col)
        ordered.append(col)
    return ordered


def _parse_groups(groups: list, known_groups: list[str]) -> list[tuple[str, bool]]:
    """Each heatmap block is ``(group_name, shuffle)``."""
    if not groups:
        raise ValueError("groups is empty.")
    known_set = set(known_groups)
    parsed: list[tuple[str, bool]] = []
    seen: set[str] = set()
    for i, item in enumerate(groups):
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError(f"groups[{i}] must be (group_name, True/False).")
        name, shuffle = item
        if not isinstance(name, str) or not name:
            raise ValueError(f"groups[{i}] needs a group name.")
        if not isinstance(shuffle, bool):
            raise ValueError(f"{name!r}: the second value must be True or False.")
        if name not in known_set:
            raise ValueError(f"Unknown group {name!r}. Available groups: {known_groups}.")
        if name in seen:
            raise ValueError(f"{name!r} is listed more than once.")
        seen.add(name)
        parsed.append((name, shuffle))
    return parsed


def _group_block(
    df: pd.DataFrame,
    rng: np.random.Generator,
    *,
    shuffle: bool,
) -> pd.DataFrame:
    """Keep every cell. ``shuffle`` only changes their order."""
    if df.empty:
        raise ValueError("Cannot plot an empty group.")
    if not shuffle:
        return df
    return df.iloc[rng.permutation(len(df))]


def _scale_matrix(
    matrix: pd.DataFrame,
    *,
    reference_rows: np.ndarray,
    log2: bool,
    zscore: bool,
    top_n: int | None,
) -> pd.DataFrame:
    work = log_transform(matrix) if log2 else matrix.astype(float)
    ref_pos = np.flatnonzero(reference_rows)
    if top_n is not None:
        if top_n < 1:
            raise ValueError(f"top_n must be >= 1 or None, got {top_n}.")
        variance = work.iloc[ref_pos].var(axis=0, ddof=0)
        keep = variance.sort_values(ascending=False).head(min(top_n, work.shape[1])).index
        keep_set = set(keep)
        work = work.loc[:, [col for col in work.columns if col in keep_set]]
    if zscore:
        ref = work.iloc[ref_pos]
        center = ref.mean(axis=0)
        scale = ref.std(axis=0, ddof=0)
        scale = scale.where(scale > 0)
        work = (work - center) / scale
        work = work.fillna(0.0)
    return work


def match_lipid_table(
    columns,
    table_path: str | Path,
    tol: float = 0.01,
) -> tuple[list, pd.Series]:
    """Match lipid-table theoretical m/z values to heatmap columns.

    Rows that share a theoretical mass are one lipid. Each matrix column is
    used at most once, keeping the closer theoretical mass.
    """
    table = pd.read_csv(table_path)
    theo_col = next((col for col in table.columns if str(col).startswith("Theoretical")), None)
    name_col = "Metabolites assignment"
    if theo_col is None or name_col not in table.columns:
        raise ValueError(
            f"{table_path} must have 'Theoretical mass, m/z' and 'Metabolites assignment' columns."
        )

    seen_theo: set[float] = set()
    rows: list[tuple[float, str]] = []
    for theo, name in zip(table[theo_col], table[name_col]):
        if pd.isna(theo) or pd.isna(name) or str(name).strip() == "":
            continue
        theo_f = float(theo)
        key = round(theo_f, 4)
        if key in seen_theo:
            continue
        seen_theo.add(key)
        rows.append((theo_f, str(name).strip()))

    cols = np.asarray([float(col) for col in columns], dtype=float)
    best: dict[object, tuple[float, str, float]] = {}
    for theo, name in rows:
        dist = np.abs(cols - theo)
        nearest = int(np.argmin(dist))
        if dist[nearest] > tol:
            continue
        column = columns[nearest]
        current = best.get(column)
        if current is None or dist[nearest] < current[0]:
            best[column] = (float(dist[nearest]), name, theo)

    if not best:
        raise ValueError(
            f"No lipids in {table_path} matched matrix m/z within tol={tol}. "
            f"Table lipids: {len(rows)}."
        )

    ordered = sorted(best, key=lambda col: float(col))
    names = pd.Series({col: best[col][1] for col in ordered})
    return ordered, names


def _apply_exclude(
    grouped: dict[str, pd.DataFrame],
    row_names: pd.Series | None,
    exclude_mz: list | None,
    exclude_names: list | None,
    tol: float,
) -> tuple[dict[str, pd.DataFrame], pd.Series | None]:
    """Drop columns by m/z or by the metabolite name used on the heatmap."""
    if not exclude_mz and not exclude_names:
        return grouped, row_names
    if tol < 0:
        raise ValueError(f"exclude_tol must be >= 0, got {tol}.")

    columns = list(next(iter(grouped.values())).columns)
    drop: set = set()
    if exclude_mz:
        mz = np.asarray([float(col) for col in columns], dtype=float)
        for target in exclude_mz:
            try:
                target_f = float(target)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"exclude_mz values must be m/z numbers, got {target!r}.") from exc
            dist = np.abs(mz - target_f)
            hits = [columns[int(i)] for i in np.flatnonzero(dist <= tol)]
            if not hits:
                nearest = columns[int(np.argmin(dist))]
                raise ValueError(
                    f"exclude_mz {target_f} matched no column within tol={tol}. "
                    f"Nearest m/z is {float(nearest):.4f}."
                )
            drop.update(hits)
    if exclude_names:
        if row_names is None:
            raise ValueError(
                "exclude_names needs metabolite names from lipid_table or name_table. "
                "Pass exclude_mz for a plot labeled by m/z."
            )
        wanted = {str(name).strip() for name in exclude_names}
        found: set[str] = set()
        for col in columns:
            if col not in row_names.index:
                continue
            metabolite = str(row_names[col]).strip()
            if metabolite in wanted:
                drop.add(col)
                found.add(metabolite)
        missing = sorted(wanted - found)
        if missing:
            raise ValueError(f"exclude_names not on this plot: {missing}.")

    keep = [col for col in columns if col not in drop]
    if not keep:
        raise ValueError("exclude removed every metabolite.")
    dropped_labels = []
    for col in columns:
        if col not in drop:
            continue
        if row_names is not None and col in row_names.index:
            dropped_labels.append(str(row_names[col]).strip())
        else:
            dropped_labels.append(f"{float(col):.4f}")
    print("excluded: " + ", ".join(dropped_labels))
    grouped = {group: frame.loc[:, keep] for group, frame in grouped.items()}
    if row_names is not None:
        row_names = row_names.reindex(keep)
    return grouped, row_names


def _linkage_order(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Ward order for rows of ``samples`` (n_samples, n_features)."""
    n = int(samples.shape[0])
    if n < 2:
        return np.arange(n), None
    distances = pdist(np.asarray(samples, dtype=float), metric="euclidean")
    distances = np.nan_to_num(distances, nan=0.0, posinf=0.0, neginf=0.0)
    z = linkage(distances, method="ward", optimal_ordering=True)
    return np.asarray(leaves_list(z), dtype=int), z


def _pattern_matrix(data: np.ndarray) -> np.ndarray:
    """Z-score each metabolite so clustering follows pattern, not abundance."""
    work = np.array(data, dtype=float, copy=True)
    work[~np.isfinite(work)] = np.nan
    mean = np.nanmean(work, axis=1, keepdims=True)
    scale = np.nanstd(work, axis=1, keepdims=True)
    mean[~np.isfinite(mean)] = 0.0
    scale[~np.isfinite(scale) | (scale == 0)] = 1.0
    work = (work - mean) / scale
    return np.nan_to_num(work, nan=0.0, posinf=0.0, neginf=0.0)


def _draw_dendrogram(ax, z, origin: float, *, horizontal: bool) -> float:
    """Draw one monochrome dendrogram. Leaf i is at ``origin + i``."""
    if z is None:
        return 0.0
    raw = dendrogram(z, no_plot=True)
    height = 0.0
    for xs, ys in zip(raw["icoord"], raw["dcoord"]):
        leaf = origin + (np.asarray(xs, dtype=float) - 5.0) / 10.0
        dist = np.asarray(ys, dtype=float)
        height = max(height, float(np.nanmax(dist)))
        if horizontal:
            ax.plot(leaf, dist, color="#333333", lw=0.6)
        else:
            ax.plot(dist, leaf, color="#333333", lw=0.6)
    return height


def _cluster_grouped_matrix(
    data: np.ndarray,
    masses: np.ndarray,
    names: np.ndarray | None,
    spans: list[tuple[str, int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, list[tuple[str, int, int, np.ndarray | None]], np.ndarray]:
    """Cluster cells inside each group, then cluster metabolites.

    Group spans stay contiguous. Returned column trees are in the new column
    coordinates. The displayed values are reordered but not rewritten.
    The last array is the metabolite permutation, top to bottom.
    """
    pattern = _pattern_matrix(data)
    blocks = []
    pattern_blocks = []
    col_trees: list[tuple[str, int, int, np.ndarray | None]] = []
    for name, start, end in spans:
        order, z = _linkage_order(pattern[:, start:end].T)
        blocks.append(data[:, start:end][:, order])
        pattern_blocks.append(pattern[:, start:end][:, order])
        col_trees.append((name, start, end, z))
    data = np.concatenate(blocks, axis=1)
    pattern = np.concatenate(pattern_blocks, axis=1)
    row_order, row_tree = _linkage_order(pattern)
    names_out = None if names is None else names[row_order]
    return data[row_order], masses[row_order], names_out, row_tree, col_trees, row_order


def _draw_mass_cell_heatmap(
    matrix: pd.DataFrame,
    labels: list[str],
    parsed: list[tuple[str, bool]],
    *,
    cmap: str,
    vmin: float | None,
    vmax: float | None,
    title: str,
    save: str | Path | None,
    dpi: int,
    colorbar_label: str,
    row_names: pd.Series | None = None,
    cluster: bool = False,
    heatmap_figsize: tuple[float, float] | None = None,
    detected: pd.DataFrame | None = None,
    nondetect_color: str | None = None,
) -> tuple[plt.Figure, list]:
    """Compact metabolite × cell heatmap. Cells stay thin so groups read as bands.

    The column list is the metabolite order from top to bottom.
    """
    masses = pd.to_numeric(pd.Series(matrix.columns), errors="coerce")
    order = np.argsort(masses.to_numpy(dtype=float), kind="mergesort")
    matrix = matrix.iloc[:, order]
    ordered_columns = list(matrix.columns)
    masses = masses.iloc[order].to_numpy(dtype=float)
    data = matrix.to_numpy(dtype=float).T
    name_values = None if row_names is None else row_names.reindex(matrix.columns).astype(str).to_numpy()

    label_arr = np.asarray(labels)
    spans: list[tuple[str, int, int]] = []
    start = 0
    for name, _shuffle in parsed:
        n = int(np.sum(label_arr == name))
        spans.append((name, start, start + n))
        start += n

    row_tree = None
    col_trees: list[tuple[str, int, int, np.ndarray | None]] = []
    if cluster:
        data, masses, name_values, row_tree, col_trees, row_order = _cluster_grouped_matrix(
            data, masses, name_values, spans
        )
        ordered_columns = [ordered_columns[int(i)] for i in row_order]

    named_rows = name_values is not None
    if named_rows:
        figsize = (10.4 if cluster else 8.8, min(18.0, max(4.8, 0.22 * len(masses))))
        y_font = 7 if len(masses) <= 40 else 5.5
    else:
        figsize = (10.0 if cluster else 8.4, 5.6 if cluster else 5.0)
        y_font = 7
    fig = plt.figure(figsize=heatmap_figsize or figsize)
    if cluster:
        grid = fig.add_gridspec(
            3,
            4,
            height_ratios=[0.14, 0.04, 1.0],
            width_ratios=[0.16, 1.0, 0.36, 0.045],
            hspace=0.03,
            wspace=0.02,
        )
        ax_dend_col = fig.add_subplot(grid[0, 1])
        ax_group = fig.add_subplot(grid[1, 1])
        ax_dend_row = fig.add_subplot(grid[2, 0])
        ax = fig.add_subplot(grid[2, 1])
        cax = fig.add_subplot(grid[2, 3])
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
    else:
        grid = fig.add_gridspec(
            2,
            2,
            height_ratios=[0.045 if heatmap_figsize is None else 0.19 / fig.get_figheight(), 1.0],
            width_ratios=[1.0, 0.035],
            hspace=0.04,
            wspace=0.03,
        )
        ax_group = fig.add_subplot(grid[0, 0])
        ax = fig.add_subplot(grid[1, 0])
        cax = fig.add_subplot(grid[1, 1])

    if detected is not None:
        shown = detected.loc[matrix.index, ordered_columns].to_numpy(dtype=bool).T
        if cluster:
            blocks = []
            for _, left, right, tree in col_trees:
                block = shown[:, left:right]
                blocks.append(block if tree is None else block[:, leaves_list(tree)])
            shown = np.concatenate(blocks, axis=1)
        data = np.ma.masked_where(~shown, data)
        cmap = plt.get_cmap(cmap).with_extremes(bad=nondetect_color)
        fig.legend(
            handles=[Patch(facecolor=nondetect_color, edgecolor="0.6", label="Not detected (0)")],
            loc="lower center", fontsize=8, frameon=False,
        )

    image = ax.imshow(
        data,
        aspect="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="none" if heatmap_figsize is not None or detected is not None else "nearest",
        origin="upper",
    )

    n_mass = len(masses)
    if named_rows:
        y_idx = np.arange(n_mass)
        y_text = [str(name) for name in name_values]
    elif cluster or n_mass <= 12:
        y_idx = np.arange(n_mass)
        y_text = [f"{masses[i]:.2f}" for i in y_idx]
    else:
        y_idx = np.unique(np.linspace(0, n_mass - 1, 8).astype(int))
        y_text = [f"{masses[i]:.2f}" for i in y_idx]
    ax.set_yticks(y_idx)
    ax.set_yticklabels(y_text, fontsize=y_font)
    ax.set_xticks([])
    ax.set_xlabel("")
    ax.set_ylabel("" if cluster and named_rows else "m/z")

    palette = plt.get_cmap("tab10")
    group_rgb = np.ones((1, len(labels), 3))
    for i, (_name, left, right) in enumerate(spans):
        group_rgb[0, left:right, :] = palette(i % palette.N)[:3]
    ax_group.imshow(group_rgb, aspect="auto", interpolation="nearest")
    for name, left, right in spans:
        ax_group.text(
            (left + right - 1) / 2,
            0,
            name,
            ha="center",
            va="center",
            fontsize=8,
            color="white",
            clip_on=True,
        )
    ax_group.set_xlim(ax.get_xlim())
    ax_group.set_xticks([])
    ax_group.set_yticks([])
    for spine in ax_group.spines.values():
        spine.set_visible(False)

    if cluster:
        col_height = 0.0
        for _name, start, _end, z in col_trees:
            col_height = max(col_height, _draw_dendrogram(ax_dend_col, z, float(start), horizontal=True))
        row_height = _draw_dendrogram(ax_dend_row, row_tree, 0.0, horizontal=False)
        ax.set_xlim(-0.5, len(labels) - 0.5)
        ax.set_ylim(n_mass - 0.5, -0.5)
        ax_group.set_xlim(ax.get_xlim())
        ax_dend_col.set_xlim(ax.get_xlim())
        ax_dend_col.set_ylim(0.0, col_height * 1.05 if col_height > 0 else 1.0)
        ax_dend_row.set_ylim(ax.get_ylim())
        ax_dend_row.set_xlim(row_height * 1.05 if row_height > 0 else 1.0, 0.0)
        for dend_ax in (ax_dend_col, ax_dend_row):
            dend_ax.set_xticks([])
            dend_ax.set_yticks([])
            for spine in dend_ax.spines.values():
                spine.set_visible(False)

    colorbar = fig.colorbar(image, cax=cax)
    colorbar.ax.tick_params(labelsize=7)
    colorbar.set_label(colorbar_label, fontsize=8)
    # Keep the title in a fixed band above the group bar. A fraction such as
    # y=0.98 sits on that bar once the figure is only a few inches tall.
    edge_pt, font_pt, gap_pt = 6, 12, 10
    fig_h_pt = fig.get_figheight() * 72.0
    top = 1.0 - (edge_pt + font_pt + gap_pt) / fig_h_pt
    if cluster:
        fig.subplots_adjust(top=top, left=0.05, right=0.96, bottom=0.09 if detected is not None else 0.05)
    else:
        fig.subplots_adjust(
            top=top,
            left=0.22 if named_rows else 0.08,
            right=0.92,
            bottom=0.09 if detected is not None else 0.06,
        )
    heatmap_pos = ax.get_position()
    fig.suptitle(
        title,
        fontsize=font_pt,
        x=(heatmap_pos.x0 + heatmap_pos.x1) / 2.0,
        y=1.0 - edge_pt / fig_h_pt,
        va="top",
        ha="center",
    )
    if save is not None:
        save = Path(save)
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    return fig, ordered_columns


def _metabolite_label(col, row_names: pd.Series | None) -> str:
    if row_names is not None and col in row_names.index and pd.notna(row_names[col]):
        return str(row_names[col])
    return f"{float(col):.4f}"


def _significance_marker(a: np.ndarray, b: np.ndarray) -> str:
    """Mann-Whitney star for the two groups inside one metabolite."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return "n/a"
    try:
        _, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    except ValueError:
        return "n/a"
    p = float(p)
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def _draw_group_boxplots(
    matrix: pd.DataFrame,
    labels: list[str],
    parsed: list[tuple[str, bool]],
    *,
    row_names: pd.Series | None,
    title: str,
    ylabel: str,
    save: str | Path | None,
    dpi: int,
) -> plt.Figure:
    """Metabolites on x. Boxes use cells with intensity > 0, and ticks show detection rate."""
    groups = [name for name, _shuffle in parsed]
    n_groups = len(groups)
    n = int(matrix.shape[1])
    if n_groups == 1:
        offsets = np.array([0.0])
    else:
        offsets = np.linspace(-0.18, 0.18, n_groups)
    width = min(0.32, 0.62 / max(n_groups, 1))
    palette = plt.get_cmap("tab10")
    colors = [palette(i % palette.N) for i in range(n_groups)]
    label_arr = np.asarray(labels)

    x_labels: list[str] = []
    by_metabolite: list[list[np.ndarray]] = []
    series: list[np.ndarray] = []
    positions: list[float] = []
    box_colors = []
    for i, col in enumerate(matrix.columns):
        name = _metabolite_label(col, row_names)
        grouped_vals: list[np.ndarray] = []
        rate_lines: list[str] = []
        values = matrix[col].to_numpy(dtype=float)
        for j, group in enumerate(groups):
            vals = values[label_arr == group]
            vals = vals[np.isfinite(vals)]
            detected = vals[vals > 0]
            total = int(vals.size)
            n_detected = int(detected.size)
            rate = 100.0 * n_detected / total if total else float("nan")
            rate_lines.append(f"{group} {rate:.0f}%" if total else f"{group} n/a")
            grouped_vals.append(detected)
            series.append(detected if n_detected else np.array([np.nan]))
            positions.append(float(i) + float(offsets[j]))
            box_colors.append(colors[j])
        x_labels.append(name + "\n" + "\n".join(rate_lines))
        by_metabolite.append(grouped_vals)

    label_font = 8 if n <= 20 else 6.5
    longest = max((len(line) for text in x_labels for line in text.split("\n")), default=4)
    label_in = label_font * 0.62 * longest / 72.0 + 0.28
    fig_w = max(6.4, 0.72 * n + 1.0)
    fig_h = 4.8 + label_in
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    bp = ax.boxplot(
        series,
        positions=positions,
        vert=True,
        widths=width,
        patch_artist=True,
        showfliers=True,
        manage_ticks=False,
        flierprops={
            "marker": "o",
            "markersize": 2.2,
            "linestyle": "none",
            "markeredgewidth": 0,
            "alpha": 0.45,
        },
    )
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
        patch.set_edgecolor("black")
        patch.set_linewidth(0.6)
        patch.set_zorder(3)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.2)
        median.set_zorder(4)
    for key in ("whiskers", "caps"):
        for artist in bp[key]:
            artist.set_color("#333333")
            artist.set_linewidth(0.6)
    for flier, color in zip(bp["fliers"], box_colors):
        flier.set_markerfacecolor(color)
        flier.set_markeredgecolor(color)
        flier.set_alpha(0.45)
        flier.set_zorder(2)

    def _finite_ys(line) -> np.ndarray:
        ys = np.asarray(line.get_ydata(), dtype=float)
        return ys[np.isfinite(ys)]

    whisker_top = np.full(n, np.nan)
    whisker_bottom = np.full(n, np.nan)
    for i in range(n):
        tops = []
        bottoms = []
        for j in range(n_groups):
            k = i * n_groups + j
            if 2 * k + 1 < len(bp["whiskers"]):
                for line in (
                    bp["whiskers"][2 * k],
                    bp["whiskers"][2 * k + 1],
                    bp["caps"][2 * k],
                    bp["caps"][2 * k + 1],
                ):
                    ys = _finite_ys(line)
                    if ys.size:
                        tops.append(float(np.max(ys)))
                        bottoms.append(float(np.min(ys)))
            if k < len(bp["fliers"]):
                ys = _finite_ys(bp["fliers"][k])
                if ys.size:
                    tops.append(float(np.max(ys)))
                    bottoms.append(float(np.min(ys)))
            if k < len(bp["medians"]):
                ys = _finite_ys(bp["medians"][k])
                if ys.size:
                    tops.append(float(np.max(ys)))
                    bottoms.append(float(np.min(ys)))
        if tops:
            whisker_top[i] = np.nanmax(tops)
            whisker_bottom[i] = np.nanmin(bottoms)

    finite_top = whisker_top[np.isfinite(whisker_top)]
    finite_bottom = whisker_bottom[np.isfinite(whisker_bottom)]
    y_span = 1.0
    if finite_top.size and finite_bottom.size:
        y_span = max(float(np.max(finite_top) - np.min(finite_bottom)), 1e-6)
    bracket_pad = y_span * 0.045
    bracket_h = y_span * 0.018
    text_top = float(np.nanmax(whisker_top)) if finite_top.size else 1.0
    for i, grouped_vals in enumerate(by_metabolite):
        if n_groups < 2 or not np.isfinite(whisker_top[i]):
            continue
        pair_idx = 0
        for left in range(n_groups):
            for right in range(left + 1, n_groups):
                y = float(whisker_top[i]) + bracket_pad + pair_idx * (bracket_h + bracket_pad * 1.8)
                x1 = float(i) + float(offsets[left])
                x2 = float(i) + float(offsets[right])
                ax.plot(
                    [x1, x1, x2, x2],
                    [y, y + bracket_h, y + bracket_h, y],
                    color="black",
                    linewidth=0.7,
                    clip_on=False,
                )
                marker = _significance_marker(grouped_vals[left], grouped_vals[right])
                ax.text(
                    (x1 + x2) / 2.0,
                    y + bracket_h,
                    marker,
                    ha="center",
                    va="bottom",
                    fontsize=7 if n <= 24 else 6,
                    clip_on=False,
                )
                text_top = max(text_top, y + bracket_h + bracket_pad)
                pair_idx += 1

    y0 = float(np.min(finite_bottom)) - bracket_pad if finite_bottom.size else 0.0
    ax.set_ylim(y0, text_top + bracket_pad)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(x_labels, rotation=90, ha="right", va="center", fontsize=label_font, rotation_mode="anchor")
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.4, color="#b0b0b0")
    ax.set_axisbelow(True)

    edge_pt, font_pt, legend_pt, gap_pt = 4, 12, 16, 8
    fig_h_pt = fig_h * 72.0
    top = 1.0 - (edge_pt + font_pt + legend_pt + gap_pt) / fig_h_pt
    left_in = 0.72
    fig.subplots_adjust(
        top=top,
        left=left_in / fig_w,
        right=1.0 - 0.16 / fig_w,
        bottom=(label_in + 0.08) / fig_h,
    )
    fig.suptitle(
        title,
        fontsize=font_pt,
        x=0.5,
        y=1.0 - edge_pt / fig_h_pt,
        va="top",
        ha="center",
    )
    handles = [
        Patch(
            facecolor=colors[j],
            edgecolor="black",
            linewidth=0.6,
            alpha=0.75,
            label=groups[j],
        )
        for j in range(n_groups)
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0 - (edge_pt + font_pt + 2) / fig_h_pt),
        frameon=False,
        fontsize=9,
        ncol=n_groups,
    )
    if save is not None:
        save = Path(save)
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    return fig


def plot_grouped_cell_heatmap(
    output_dir: str | Path,
    *,
    norm: str,
    group_map: dict[str, str],
    groups: list | None = None,
    random_state: int = 0,
    features: list | None = None,
    feature_tol: float = 0.005,
    top_n: int | None = None,
    lipid_table: str | Path | None = None,
    match_tol: float = 0.01,
    exclude_mz: list | None = None,
    exclude_names: list | None = None,
    exclude_tol: float = 0.01,
    drop_lipid_table: bool = False,
    name_table: str | Path | None = None,
    cluster: bool = False,
    log2: bool = True,
    zscore: bool = True,
    cmap: str = "jet",
    nondetect_color: str | None = None,
    heatmap_figsize: tuple[float, float] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    title: str | None = None,
    save: str | Path | None = None,
    boxplots: bool = False,
    boxplot_save: str | Path | None = None,
    show: bool = False,
    dpi: int = 300,
):
    """Plot a metabolite × cell heatmap from ``scMAP_test`` normalized CSVs.

    This follows the usual single-cell heatmap: log-transform, z-score each
    metabolite across cells, then draw cells as thin columns grouped by
    ``group_map``. The color range is clipped so one cell does not set the scale.

    ``groups`` is ``[(group_name, shuffle), ...]`` from left to right.
    ``shuffle=True`` randomly reorders cells inside the pooled replicates.
    ``shuffle=False`` keeps the original file and cell order.
    ``lipid_table`` keeps columns that match the table. ``drop_lipid_table``
    removes those columns and plots everything else. ``name_table`` labels
    columns with metabolite names. ``exclude_mz`` and ``exclude_names`` drop
    metabolites after that filter. ``cluster=True`` reorders metabolites and,
    within each group, cells by Ward clustering.

    ``boxplots=True`` draws the same metabolites left to right in heatmap order.
    Each metabolite has one box per group. Boxes and the Mann-Whitney marker
    use normalized intensities above 0. The tick label also gives each group's
    detection rate, the share of cells with intensity above 0.
    """
    if not group_map:
        raise ValueError("group_map is empty.")
    if groups is None:
        raise ValueError("groups is missing. Pass [(group_name, shuffle), ...].")

    known_groups = list(dict.fromkeys(group_map.values()))
    parsed = _parse_groups(groups, known_groups)
    files = [file_name for file_name, label in group_map.items() if label in {name for name, _ in parsed}]

    per_file = load_selected_per_file_norm(output_dir, files, norm=norm)
    merged = load_merged_norm(per_file=per_file)
    file_level = merged.index.get_level_values("File")
    grouped = {}
    for name, _shuffle in parsed:
        frame = merged.loc[file_level.isin([file_name for file_name, label in group_map.items() if label == name])]
        if frame.empty:
            raise ValueError(f"Group {name!r} has no cells.")
        grouped[name] = frame

    row_names = None
    if lipid_table is not None:
        matched, names = match_lipid_table(merged.columns, lipid_table, match_tol)
        if drop_lipid_table:
            keep = [col for col in merged.columns if col not in set(matched)]
            if not keep:
                raise ValueError("Every metabolite column matched the lipid table; nothing left to plot.")
            if name_table is None:
                print(f"lipid table: dropped {len(matched)} matched columns, {len(keep)} left")
            else:
                _, names = match_lipid_table(keep, name_table, match_tol)
                labeled = names.to_dict()
                row_names = pd.Series({col: labeled.get(col, f"{float(col):.4f}") for col in keep})
                n_named = sum(col in labeled for col in keep)
                print(
                    f"lipid table: dropped {len(matched)} matched columns, "
                    f"{len(keep)} left, {n_named} named"
                )
        else:
            keep = matched
            row_names = names
            print(f"lipid table: kept {len(matched)} matched columns")
        grouped = {group: frame.loc[:, keep] for group, frame in grouped.items()}
        top_n = None
    elif features is not None:
        if len(features) == 0:
            raise ValueError("features is empty. Use None to keep every metabolite.")
        keep = _resolve_features(features, merged.columns, feature_tol)
        grouped = {group: frame.loc[:, keep] for group, frame in grouped.items()}

    if name_table is not None and row_names is None:
        cols = list(next(iter(grouped.values())).columns)
        _, names = match_lipid_table(cols, name_table, match_tol)
        labeled = names.to_dict()
        row_names = pd.Series({col: labeled.get(col, f"{float(col):.4f}") for col in cols})
        print(f"name table: named {sum(col in labeled for col in cols)} of {len(cols)}")

    grouped, row_names = _apply_exclude(grouped, row_names, exclude_mz, exclude_names, exclude_tol)

    labels: list[str] = []
    pieces: list[pd.DataFrame] = []
    for i, (name, shuffle) in enumerate(parsed):
        rng = np.random.default_rng(None if random_state is None else random_state + i)
        piece = _group_block(grouped[name], rng, shuffle=shuffle)
        pieces.append(piece)
        labels.extend([name] * len(piece))
    matrix = pd.concat(pieces, axis=0)
    matrix.index = pd.Index([f"r{i:05d}" for i in range(len(matrix))], name="Cell")
    normalized = matrix.copy()
    matrix = _scale_matrix(
        matrix,
        reference_rows=np.ones(len(matrix), dtype=bool),
        log2=log2,
        zscore=zscore,
        top_n=top_n,
    )
    if vmin is None and vmax is None and zscore:
        vmin, vmax = -2.0, 2.0
    if title is None:
        title = "Heatmap"
    value_label = "z-score" if zscore else ("log2" if log2 else "intensity")

    if norm == "sum" and not zscore:
        value_label = "log2 signal fraction" if log2 else "signal fraction"

    counts = pd.Series(labels).value_counts()
    count_text = ", ".join(
        f"{name}={int(counts[name])} ({'shuffled' if shuffle else 'file order'})"
        for name, shuffle in parsed
    )
    print(f"norm={norm}  cells: {count_text}  metabolites={matrix.shape[1]}")
    if save is not None:
        print(f"saved: {Path(save)}")

    fig, ordered_columns = _draw_mass_cell_heatmap(
        matrix,
        labels,
        parsed,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        title=title,
        save=save,
        dpi=dpi,
        colorbar_label=value_label,
        heatmap_figsize=heatmap_figsize,
        detected=normalized.gt(0) if nondetect_color is not None else None,
        nondetect_color=nondetect_color,
        row_names=row_names,
        cluster=cluster,
    )
    box_fig = None
    if boxplots or boxplot_save is not None:
        ordered = list(ordered_columns)
        box_fig = _draw_group_boxplots(
            normalized.loc[:, ordered],
            labels,
            parsed,
            row_names=None if row_names is None else row_names.reindex(ordered),
            title=title,
            ylabel="signal fraction (> 0)" if norm == "sum" else "normalized intensity (> 0)",
            save=boxplot_save,
            dpi=dpi,
        )
        if boxplot_save is not None:
            print(f"saved: {Path(boxplot_save)}")
    if show:
        plt.show()
    plt.close(fig)
    if box_fig is not None:
        plt.close(box_fig)
    if show:
        return None
    return fig
