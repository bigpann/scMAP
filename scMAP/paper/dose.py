"""Dose boxplots for one stimulation condition.

Nine PC/PE species sit on the x-axis, three from each saturation class.
Each species has one box per dose of that stimulant. Boxes use cells with
intensity above 0.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from scMAP.paper.heatmap import match_lipid_table
from scMAP.plot.io import load_merged_norm, load_selected_per_file_norm

__all__ = ["plot_stim_dose_boxplots"]

_CLASS_FACE = ("#4C78A8", "#F2C14E", "#E07A3D")
_CLASS_INK = ("#2C5F8A", "#8A6A00", "#C45C1A")
_DOSE_COLORS = ("#B0B0B0", "#C6DBEF", "#6BAED6", "#2171B5", "#08306B")


def _columns_for_names(columns, table: str | Path, names: list[str], tol: float) -> tuple[list, list[str]]:
    """Keep ``names`` in the given order, matched through one lipid table."""
    if not names:
        raise ValueError(f"{table} has an empty metabolite list.")
    ordered, series = match_lipid_table(columns, table, tol)
    lookup: dict[str, object] = {}
    duplicated: list[str] = []
    for col, metabolite in series.items():
        key = str(metabolite).strip()
        if key in lookup:
            duplicated.append(key)
        lookup[key] = col
    if duplicated:
        raise ValueError(f"Duplicate metabolite names in {table}: {sorted(set(duplicated))}.")
    missing = [str(name).strip() for name in names if str(name).strip() not in lookup]
    if missing:
        available = ", ".join(str(series[col]) for col in ordered)
        raise ValueError(
            f"Names not matched in {table}: {missing}. Matched names: {available}."
        )
    chosen = []
    labels = []
    for name in names:
        key = str(name).strip()
        chosen.append(lookup[key])
        labels.append(key)
    return chosen, labels


def _finite_ys(line) -> np.ndarray:
    ys = np.asarray(line.get_ydata(), dtype=float)
    return ys[np.isfinite(ys)]


def plot_stim_dose_boxplots(
    output_dir: str | Path,
    *,
    norm: str,
    stimulant: str,
    doses: list[str],
    lipid_classes: list[tuple[str, str | Path, list[str]]],
    dose_labels: list[str] | None = None,
    match_tol: float = 0.01,
    title: str | None = None,
    ylabel: str = "normalized intensity (> 0)",
    save: str | Path | None = None,
    show: bool = False,
    dpi: int = 300,
):
    """Boxplots of selected PC/PE species across doses of one stimulant.

    ``doses`` are the file suffixes after ``stimulant``, for example
    ``["ctrl", "10uM", "25uM", "50uM", "100uM"]`` reads ``LA_ctrl``,
    ``LA_10uM``, and so on.
    ``lipid_classes`` is ``[(class label, csv path, [metabolite name, ...]), ...]``.
    Names must match the ``Metabolites assignment`` column of that csv.
    """
    stimulant = str(stimulant).strip()
    if not stimulant:
        raise ValueError("stimulant is empty.")
    if len(doses) < 2:
        raise ValueError("doses needs the control and at least one concentration.")
    if dose_labels is None:
        dose_labels = [str(dose) for dose in doses]
    if len(dose_labels) != len(doses):
        raise ValueError("dose_labels must have one entry per dose.")
    if not lipid_classes:
        raise ValueError("lipid_classes is empty.")

    file_names = [f"{stimulant}_{dose}" for dose in doses]
    per_file = load_selected_per_file_norm(output_dir, file_names, norm=norm)
    merged = load_merged_norm(per_file=per_file)

    chosen: list = []
    met_labels: list[str] = []
    class_ids: list[int] = []
    for class_i, (class_label, table, names) in enumerate(lipid_classes):
        if not str(class_label).strip():
            raise ValueError("A lipid class label is empty.")
        cols, labels = _columns_for_names(merged.columns, table, list(names), match_tol)
        chosen.extend(cols)
        met_labels.extend(labels)
        class_ids.extend([class_i] * len(cols))
        paired = ", ".join(f"{label} ({float(col):.4f})" for label, col in zip(labels, cols))
        print(f"{stimulant} {class_label}: {paired}")

    file_level = merged.index.get_level_values("File")
    pieces: list[pd.DataFrame] = []
    row_labels: list[str] = []
    for file_name, dose_label in zip(file_names, dose_labels):
        frame = merged.loc[file_level == file_name, chosen]
        if frame.empty:
            raise ValueError(f"{file_name} has no cells.")
        pieces.append(frame)
        row_labels.extend([str(dose_label)] * len(frame))
    matrix = pd.concat(pieces, axis=0)
    fig = _draw_dose_boxplots(
        matrix.to_numpy(dtype=float),
        row_labels,
        met_labels,
        class_ids,
        [str(label) for label, _, _ in lipid_classes],
        [str(label) for label in dose_labels],
        title=title or f"{stimulant} induce Macrophage",
        ylabel=ylabel,
        save=save,
        dpi=dpi,
    )
    if save is not None:
        print(f"saved: {Path(save)}")
    if show:
        plt.show()
        plt.close(fig)
        return None
    return fig


def _draw_dose_boxplots(
    values: np.ndarray,
    row_labels: list[str],
    met_labels: list[str],
    class_ids: list[int],
    class_labels: list[str],
    dose_labels: list[str],
    *,
    title: str,
    ylabel: str,
    save: str | Path | None,
    dpi: int,
) -> plt.Figure:
    n_doses = len(dose_labels)
    n = len(met_labels)
    if values.shape != (len(row_labels), n):
        raise ValueError("Boxplot matrix shape does not match the labels.")
    label_arr = np.asarray(row_labels)
    dose_colors = [_DOSE_COLORS[j % len(_DOSE_COLORS)] for j in range(n_doses)]
    offsets = np.linspace(-0.40, 0.40, n_doses)
    width = min(0.15, 0.72 / n_doses)

    x_centers: list[float] = []
    x = 0.0
    previous_class = None
    for class_id in class_ids:
        if previous_class is not None and class_id != previous_class:
            x += 0.75
        x_centers.append(x)
        x += 1.2
        previous_class = class_id
    x_centers_arr = np.asarray(x_centers, dtype=float)

    series: list[np.ndarray] = []
    positions: list[float] = []
    box_colors: list = []
    for i in range(n):
        column = values[:, i]
        for j, dose in enumerate(dose_labels):
            vals = column[label_arr == dose]
            vals = vals[np.isfinite(vals)]
            detected = vals[vals > 0]
            series.append(detected if detected.size else np.array([np.nan]))
            positions.append(float(x_centers_arr[i] + offsets[j]))
            box_colors.append(dose_colors[j])

    longest = max((len(label) for label in met_labels), default=4)
    label_in = 8 * 0.52 * longest / 72.0 + 0.55
    fig_w = max(11.0, 1.05 * (float(x_centers_arr[-1] - x_centers_arr[0]) + 2.2))
    fig_h = 5.2 + label_in
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    for class_id, class_label in enumerate(class_labels):
        members = [i for i, owned in enumerate(class_ids) if owned == class_id]
        if not members:
            continue
        left = float(x_centers_arr[members[0]]) - 0.62
        right = float(x_centers_arr[members[-1]]) + 0.62
        color = _CLASS_FACE[class_id % len(_CLASS_FACE)]
        ax.axvspan(left, right, color=color, alpha=0.12, zorder=0, linewidth=0)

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
            "markersize": 2.0,
            "linestyle": "none",
            "markeredgewidth": 0,
            "alpha": 0.35,
        },
    )
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.9)
        patch.set_edgecolor("black")
        patch.set_linewidth(0.6)
        patch.set_zorder(3)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.1)
        median.set_zorder(4)
    for key in ("whiskers", "caps"):
        for artist in bp[key]:
            artist.set_color("#333333")
            artist.set_linewidth(0.6)
    for flier, color in zip(bp["fliers"], box_colors):
        flier.set_markerfacecolor(color)
        flier.set_markeredgecolor(color)
        flier.set_alpha(0.35)
        flier.set_zorder(2)

    box_top = np.full(len(series), np.nan)
    box_bottom = np.full(len(series), np.nan)
    for k in range(len(series)):
        tops = []
        bottoms = []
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
            box_top[k] = np.nanmax(tops)
            box_bottom[k] = np.nanmin(bottoms)

    finite_top = box_top[np.isfinite(box_top)]
    finite_bottom = box_bottom[np.isfinite(box_bottom)]
    y_span = 1.0
    if finite_top.size and finite_bottom.size:
        y_span = max(float(np.max(finite_top) - np.min(finite_bottom)), 1e-6)
    pad = y_span * 0.04
    text_top = float(np.max(finite_top)) if finite_top.size else 1.0
    y0 = float(np.min(finite_bottom)) - pad if finite_bottom.size else 0.0
    ax.set_ylim(y0, text_top + pad)
    ax.set_xlim(float(x_centers_arr[0]) - 0.85, float(x_centers_arr[-1]) + 0.85)
    ax.set_xticks(x_centers_arr)
    ax.set_xticklabels(met_labels, rotation=55, ha="right", va="top", fontsize=8, rotation_mode="anchor")
    ax.set_ylabel(ylabel, fontsize=10)
    ax.tick_params(axis="y", labelsize=8)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.4, color="#b0b0b0")
    ax.set_axisbelow(True)

    class_y = -0.34
    for class_id, class_label in enumerate(class_labels):
        members = [i for i, owned in enumerate(class_ids) if owned == class_id]
        if not members:
            continue
        left = float(x_centers_arr[members[0]])
        right = float(x_centers_arr[members[-1]])
        color = _CLASS_INK[class_id % len(_CLASS_INK)]
        ax.annotate(
            "",
            xy=(left, class_y),
            xytext=(right, class_y),
            xycoords=("data", "axes fraction"),
            textcoords=("data", "axes fraction"),
            arrowprops={"arrowstyle": "-", "color": color, "lw": 1.4},
            annotation_clip=False,
        )
        ax.text(
            (left + right) / 2.0,
            class_y - 0.025,
            class_label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=11,
            color=color,
            clip_on=False,
        )

    edge_pt, font_pt, legend_pt, gap_pt = 6, 14, 18, 8
    fig_h_pt = fig_h * 72.0
    top = 1.0 - (edge_pt + font_pt + legend_pt + gap_pt) / fig_h_pt
    fig.subplots_adjust(
        top=top,
        left=0.78 / fig_w,
        right=1.0 - 0.25 / fig_w,
        bottom=(label_in + 0.35) / fig_h,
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
        Patch(facecolor=dose_colors[j], edgecolor="black", linewidth=0.6, label=dose_labels[j])
        for j in range(n_doses)
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0 - (edge_pt + font_pt + 2) / fig_h_pt),
        frameon=False,
        fontsize=9,
        ncol=n_doses,
    )
    if save is not None:
        save = Path(save)
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    return fig
