"""Pie charts of PC/PE class composition in each group."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from scMAP.paper.heatmap import match_lipid_table
from scMAP.plot.io import load_merged_norm, load_selected_per_file_norm

__all__ = ["plot_pc_pe_composition_pies"]

_CLASS_COLORS = {
    "Saturated": "#4C78A8",
    "Moderately unsaturated": "#F2C14E",
    "Polyunsaturated": "#E07A3D",
}


def _group_names(groups: list) -> list[str]:
    names: list[str] = []
    for item in groups:
        if isinstance(item, (tuple, list)):
            if not item:
                raise ValueError("groups contains an empty entry.")
            names.append(str(item[0]))
        else:
            names.append(str(item))
    if len(names) < 2:
        raise ValueError("Need at least two groups.")
    if len(set(names)) != len(names):
        raise ValueError(f"Group names must be unique, got {names}.")
    return names


def _assign_classes(
    columns,
    class_tables: list[tuple[str, str | Path]],
    tol: float,
    exclude_names: list[str] | None,
    exclude_mz: list | None,
) -> dict[str, list]:
    """Assign each matrix column to one class. Earlier classes keep a shared column."""
    excluded_names = {str(name).strip() for name in (exclude_names or [])}
    excluded_mz = [float(mz) for mz in (exclude_mz or [])]
    found_names: set[str] = set()
    found_mz: set[float] = set()
    assigned: dict[object, str] = {}
    by_class: dict[str, list] = {label: [] for label, _path in class_tables}
    for label, path in class_tables:
        matched, names = match_lipid_table(columns, path, tol)
        kept = 0
        for col in matched:
            metabolite = str(names[col]).strip()
            mz = float(col)
            if metabolite in excluded_names or any(abs(mz - target) <= tol for target in excluded_mz):
                if metabolite in excluded_names:
                    found_names.add(metabolite)
                for target in excluded_mz:
                    if abs(mz - target) <= tol:
                        found_mz.add(target)
                print(f"excluded from {label}: {metabolite}")
                continue
            if col in assigned:
                print(f"{metabolite} already in {assigned[col]}, not counted again in {label}")
                continue
            assigned[col] = label
            by_class[label].append(col)
            kept += 1
        print(f"{label}: {kept} lipids")
        if kept == 0:
            raise ValueError(f"{label} has no lipids left after matching and exclusion.")
    missing_names = sorted(excluded_names - found_names)
    if missing_names:
        raise ValueError(f"exclude_names not in these class tables: {missing_names}.")
    missing_mz = [mz for mz in excluded_mz if mz not in found_mz]
    if missing_mz:
        raise ValueError(f"exclude_mz not in these class tables within tol={tol}: {missing_mz}.")
    return by_class


def plot_pc_pe_composition_pies(
    output_dir: str | Path,
    *,
    norm: str,
    group_map: dict[str, str],
    groups: list,
    class_tables: list[tuple[str, str | Path]],
    match_tol: float = 0.01,
    exclude_names: list[str] | None = None,
    exclude_mz: list | None = None,
    title: str | None = None,
    save: str | Path | None = None,
    show: bool = False,
    dpi: int = 300,
):
    """Pie of PC/PE class composition for each group.

    Sum each class within each cell and divide by that cell's total signal
    across the matched classes. Average eligible cells within each file, then
    average the file means equally within each group.
    """
    if not class_tables:
        raise ValueError("class_tables is empty.")
    labels_in_order = [label for label, _path in class_tables]
    if len(set(labels_in_order)) != len(labels_in_order):
        raise ValueError(f"Class names must be unique, got {labels_in_order}.")

    group_names = _group_names(groups)
    wanted = set(group_names)
    files = [file_name for file_name, label in group_map.items() if label in wanted]
    if not files:
        raise ValueError("group_map has no files for the requested groups.")

    per_file = load_selected_per_file_norm(output_dir, files, norm=norm)
    expr = load_merged_norm(per_file=per_file)
    by_class = _assign_classes(expr.columns, class_tables, match_tol, exclude_names, exclude_mz)
    class_signal = pd.DataFrame({
        label: expr.loc[:, columns].sum(axis=1)
        for label, columns in by_class.items()
    })
    totals = class_signal.sum(axis=1)
    valid = totals > 0
    fractions = class_signal.loc[valid].div(totals.loc[valid], axis="index")
    file_means = fractions.groupby(level="File").mean()
    file_counts = fractions.groupby(level="File").size()
    shares: list[tuple[str, pd.Series, int]] = []
    for group in group_names:
        members = [name for name in files if group_map[name] == group]
        if not members:
            raise ValueError(f"Group {group!r} has no files.")
        for name in members:
            if name not in file_means.index:
                raise ValueError(f"{name!r} has no cells with positive matched PC/PE signal.")
            count = int(file_counts[name])
            excluded = len(per_file[name]) - count
            shown = ", ".join(f"{label} {file_means.at[name, label]:.1%}" for label in labels_in_order)
            print(f"{name} ({count} cells, {excluded} with zero PC/PE signal excluded): {shown}")
        mean = file_means.loc[members].mean(axis=0)
        shares.append((group, mean, len(members)))
        shown = ", ".join(f"{label} {mean[label]:.1%}" for label in labels_in_order)
        print(f"{group} ({len(members)} equally weighted files): {shown}")

    colors = [_CLASS_COLORS.get(label, f"C{i}") for i, label in enumerate(labels_in_order)]
    fig, axes = plt.subplots(1, len(shares), figsize=(4.6 * len(shares), 5.2))
    if len(shares) == 1:
        axes = [axes]
    for ax, (group, share, n_files) in zip(axes, shares):
        _wedges, _texts, autotexts = ax.pie(
            [float(share[label]) for label in labels_in_order],
            colors=colors,
            startangle=90,
            counterclock=False,
            autopct=lambda pct: f"{pct:.1f}%" if pct >= 1 else "",
            wedgeprops={"linewidth": 0.8, "edgecolor": "white"},
        )
        for text in autotexts:
            text.set_color("white")
            text.set_fontsize(11)
        ax.set_title(f"{group} (n={n_files} files)", fontsize=12)
    handles = [
        Patch(facecolor=color, edgecolor="white", label=label)
        for label, color in zip(labels_in_order, colors)
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=len(labels_in_order),
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(title or "PC/PE composition", fontsize=13, y=0.995)
    dropped = ", ".join(str(name) for name in (exclude_names or []))
    exclusion = f" Excluding {dropped}." if dropped else ""
    fig.text(
        0.5,
        0.01,
        "Cell fractions are averaged within each file.\n"
        "Each file contributes equally to its group."
        + exclusion,
        ha="center",
        va="bottom",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.10, 1, 0.88))
    if save is not None:
        save = Path(save)
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
        print(f"saved: {save}")
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig
