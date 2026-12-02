"""Publication-style plots for the xkx donor-profile notebook."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


PATIENT_COLORS = ("#216985", "#b95635")
METHOD_LABELS = {"gmean": "Scaled gmean", "sqrt_share": "Square-root lipid shares", "clr": "CLR"}
SPACE_LABELS = {
    "gmean_PCA10": "gmean PCA (10 dimensions)",
    "sqrt_share": "Square-root lipid shares",
    "gmean_UMAP2": "gmean UMAP (2 dimensions)",
}
TYPE_ORDER = ("T", "CD4", "CD8", "B", "NK", "Monocyte", "PBMC")


def _ordered_types(values) -> list[str]:
    available = set(values)
    return [kind for kind in TYPE_ORDER if kind in available] + sorted(available - set(TYPE_ORDER))


def _patient_bars(ax, values: pd.DataFrame, ylabel: str, *, percentage: bool = False):
    x = np.arange(len(values))
    for i, (patient, color) in enumerate(zip(("1", "2"), PATIENT_COLORS, strict=True)):
        ax.bar(x + (i - 0.5) * 0.36, values[patient], width=0.34, color=color, label=f"Patient {patient}")
    ax.set_xticks(x, values.index)
    ax.set_ylabel(ylabel)
    if percentage:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))


def plot_export_qc(qc: pd.DataFrame, neighbors: pd.DataFrame):
    """Compare detection, anchor fraction and same-patient neighborhoods."""
    kinds = _ordered_types(qc["cell_type"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
    for ax, metric, title, label, percentage in (
        (axes[0], "median_detected_peaks", "A  Peak detection", "Median detected m/z per cell", False),
        (axes[1], "median_anchor_over_tic", "B  Anchor fraction", "Median 760.5851 / TIC per cell", True),
    ):
        values = qc.pivot(index="cell_type", columns="patient", values=metric).reindex(kinds)
        _patient_bars(ax, values, label, percentage=percentage)
        ax.set_title(title, loc="left")
    axes[0].set_ylim(0, qc["median_detected_peaks"].max() * 1.23)
    axes[0].legend(loc="upper left", ncol=2)

    ax = axes[2]
    pure = _ordered_types(neighbors["cell_type"])
    rates = neighbors.pivot(index="cell_type", columns="space", values="same_patient").reindex(pure)
    markers = ("o", "s", "^")
    for i, space in enumerate(key for key in SPACE_LABELS if key in rates.columns):
        ax.plot(pure, rates[space], marker=markers[i], lw=1.6,
                color=("#216985", "#b95635", "#5b6784")[i], label=SPACE_LABELS[space])
    baseline = neighbors.drop_duplicates("cell_type").set_index("cell_type").loc[pure, "random_baseline"]
    ax.plot(pure, baseline, color="#66757c", linestyle="--", label="Random mixing")
    ax.set(ylim=(0.40, 1.04), ylabel="Same-patient share of 15 neighbors")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_title("C  Within-type neighborhoods", loc="left")
    ax.legend(loc="center right", fontsize=8)
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=28)
    fig.suptitle("Patient / acquisition differences persist after normalization")
    return fig


def plot_raw_qc(raw: pd.DataFrame):
    """Compare absolute raw TIC and anchor intensities at sampled cell apices."""
    kinds = _ordered_types(raw["cell_type"])
    summary = raw.groupby(["cell_type", "patient"])[["raw_tic", "raw_anchor"]].median()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, column, title in zip(
        axes,
        ("raw_tic", "raw_anchor"),
        ("A  Total ion signal", "B  m/z 760.5851 anchor"),
        strict=True,
    ):
        values = summary[column].unstack("patient").reindex(kinds)
        for (_, row), y in zip(values.iterrows(), range(len(values)), strict=True):
            ax.plot(row, [y, y], color="#afbac0", zorder=1)
            ax.text(row.max() * 1.14, y, f"{row['2'] / row['1']:.1f}×", va="center", fontsize=8)
        for patient, color in zip(("1", "2"), PATIENT_COLORS, strict=True):
            ax.scatter(values[patient], range(len(values)), color=color, label=f"Patient {patient}", zorder=2)
        ax.set(
            xscale="log", yticks=range(len(kinds)), yticklabels=kinds,
            xlabel="Median raw intensity (instrument units)", title=title,
            xlim=(values.min().min() / 1.4, values.max().max() * 2.2),
        )
        ax.invert_yaxis()
    axes[0].legend(loc="lower left")
    fig.suptitle(f"Raw apex intensities  ·  {len(raw):,} events  ·  folds are Patient 2 / Patient 1")
    return fig


def plot_sample_distances(distances: pd.DataFrame, n_peaks: int):
    """Show distances between file-level aggregates on the common lipid panel."""
    kinds = _ordered_types(name.rsplit("_", 1)[0] for name in distances.index)
    order = [f"{kind}_{patient}" for kind in kinds for patient in ("1", "2")]
    values = distances.loc[order, order].to_numpy()
    fig, ax = plt.subplots(figsize=(8.5, 7.1), layout="constrained")
    upper = float(values.max()) or 1.0
    im = ax.imshow(values, cmap="Blues", vmin=0, vmax=upper)
    for i in range(len(order)):
        for j in range(len(order)):
            value = values[i, j]
            ax.text(j, i, f"{value:.2f}" if i != j else "–", ha="center", va="center",
                    fontsize=8, color="white" if value > 0.58 * upper else "#172c37")
    for position in np.arange(1.5, len(order) - 1, 2):
        ax.axhline(position, color="white", lw=1.2)
        ax.axvline(position, color="white", lw=1.2)
    ax.set_xticks(range(len(order)), order, rotation=40, ha="right")
    ax.set_yticks(range(len(order)), order)
    ax.set_title(f"Distances between sample lipid profiles  ·  {n_peaks} common peaks", loc="left")
    fig.colorbar(im, ax=ax, shrink=0.73, label="RMS centered log₂-ratio difference")
    return fig


def plot_ratio_effects(candidates: pd.DataFrame, top_per_type: int = 2):
    """Contrast each patient's effect with the magnitude of the patient gap."""
    kinds = _ordered_types(candidates["cell_type"])
    picks = pd.concat([candidates.loc[candidates["cell_type"] == kind].head(top_per_type) for kind in kinds])
    fig, ax = plt.subplots(figsize=(9.7, max(4.1, len(picks) * 0.34 + 2.1)), layout="constrained")
    for y, row in enumerate(picks.itertuples()):
        ax.plot([row.log2_effect_1, row.log2_effect_2], [y, y], color="#a7b5bc", zorder=1)
        ax.scatter(row.log2_effect_1, y, color=PATIENT_COLORS[0], s=38, zorder=3)
        ax.scatter(row.log2_effect_2, y, color=PATIENT_COLORS[1], s=38, zorder=3)
        ax.scatter(row.log2_patient_gap, y, marker="|", color="#343f46", s=90, zorder=2)
    labels = [f"{r.cell_type}    {r.numerator_mz:.4f} / {r.denominator_mz:.4f}" for r in picks.itertuples()]
    ax.set(yticks=range(len(labels)), yticklabels=labels,
           xlabel="Within-patient type contrast or between-patient gap (log₂)", xlim=(0, None))
    ax.invert_yaxis()
    handles = [Line2D([], [], color=c, marker="o", linestyle="", label=f"Patient {p} effect")
               for p, c in zip(("1", "2"), PATIENT_COLORS, strict=True)]
    handles.append(Line2D([], [], color="#343f46", marker="|", linestyle="", label="Between-patient gap"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    ax.set_title("Candidate lipid ratios with consistent contrasts in both patients", loc="left")
    return fig


def plot_ratio_distribution(expr: pd.DataFrame, labels: pd.DataFrame, numerator: float, denominator: float):
    """Display distributions and joint detection by sample; zeros are omitted."""
    pair = expr[[numerator, denominator]]
    detected = pair.gt(0).all(axis=1)
    ratio = (np.log2(pair.loc[detected, numerator]) - np.log2(pair.loc[detected, denominator]))
    kinds = _ordered_types(labels["cell_type"])
    fig, ax = plt.subplots(figsize=(11.6, 4.4), layout="constrained")
    for i, (patient, color) in enumerate(zip(("1", "2"), PATIENT_COLORS, strict=True)):
        files = [f"{kind}_{patient}" for kind in kinds]
        positions = np.arange(len(files)) + (i - 0.5) * 0.32
        values = [ratio.loc[ratio.index.get_level_values("file") == name].to_numpy() for name in files]
        boxes = ax.boxplot(values, positions=positions, widths=0.28, patch_artist=True,
                           showfliers=False, manage_ticks=False,
                           medianprops={"color": "white", "linewidth": 1.6})
        for name, box, x in zip(files, boxes["boxes"], positions, strict=True):
            box.set(facecolor=color, edgecolor=color)
            ax.text(x, 0.02, f"{detected.loc[name].mean():.0%}", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8, color=color)
    ax.set_xticks(np.arange(len(kinds)), kinds)
    ax.set_ylabel(f"log₂({numerator:.4f} / {denominator:.4f})")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - (hi - lo) * 0.10, hi)
    ax.legend(handles=[Line2D([], [], color=c, linewidth=6, label=f"Patient {p}")
                       for p, c in zip(("1", "2"), PATIENT_COLORS, strict=True)], loc="upper right")
    ax.set_title("Single-cell ratio by sample  ·  labels show joint detection", loc="left")
    return fig


def plot_transfer_confusion(confusion: pd.DataFrame, method: str):
    """Show row-normalized leave-one-patient-out predictions separately by fold."""
    counts = confusion.loc[confusion["method"].eq(method)]
    kinds = _ordered_types(counts["cell_type"])
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), layout="constrained")
    for test_patient, ax in zip(("1", "2"), axes, strict=True):
        matrix = counts.loc[counts["patient"].eq(test_patient)].pivot(
            index="cell_type", columns="predicted", values="cells",
        ).reindex(index=kinds, columns=kinds).fillna(0)
        fractions = matrix.div(matrix.sum(axis=1), axis=0)
        im = ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
        for i, row in enumerate(fractions.to_numpy()):
            for j, value in enumerate(row):
                ax.text(j, i, f"{value:.0%}", ha="center", va="center",
                        color="white" if value >= 0.60 else "#172c37")
        ax.set_xticks(range(len(kinds)), kinds, rotation=35, ha="right")
        ax.set_yticks(range(len(kinds)), kinds)
        ax.set(xlabel="Predicted cell type", ylabel="Known cell type")
        macro_recall = np.diag(fractions).mean()
        ax.set_title(f"Patient {3 - int(test_patient)} → {test_patient}  ·  mean recall {macro_recall:.0%}")
    fig.colorbar(im, ax=list(axes), shrink=0.77, format=PercentFormatter(xmax=1), label="Share within known type")
    fig.suptitle(f"Leave-one-patient-out classification  ·  {METHOD_LABELS[method]}")
    return fig


def plot_pbmc_reference(distances: pd.DataFrame, pbmc: pd.DataFrame, transfer: pd.DataFrame, method: str):
    """Show PBMC proximity and compare cross-patient coverage with purified controls."""
    kinds = _ordered_types(name.rsplit("_", 1)[0] for name in distances.index if not name.startswith("PBMC_"))
    refs = [f"{kind}_{patient}" for kind in kinds for patient in ("1", "2")]
    fig = plt.figure(figsize=(12, 6.1), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.40, 1])
    upper = distances.loc[["PBMC_1", "PBMC_2"], refs].to_numpy().max()
    for i, patient in enumerate(("1", "2")):
        ax = fig.add_subplot(grid[i, 0])
        values = distances.loc[f"PBMC_{patient}", refs]
        colors = ["#216985" if name.endswith(f"_{patient}") else "#a7b5bc" for name in refs]
        ax.barh(np.arange(len(refs)), values, color=colors)
        ax.set(xlim=(0, upper * 1.12), yticks=np.arange(len(refs)), yticklabels=refs)
        ax.set_title(f"{'AB'[i]}  PBMC_{patient} to purified sample profiles", loc="left")
        ax.set_xlabel("RMS centered log₂-ratio difference (lower is closer)")
        ax.invert_yaxis()
        if i == 0:
            ax.legend(handles=[
                Line2D([], [], lw=6, color="#216985", label="Same patient"),
                Line2D([], [], lw=6, color="#a7b5bc", label="Other patient"),
            ], fontsize=8, loc="lower right")

    ax = fig.add_subplot(grid[:, 1])
    reference = transfer.loc[transfer["method"].eq(method)].assign(
        outside=lambda rows: rows["cells"] * (1 - rows["reference_support"]),
    ).groupby("patient")[["outside", "cells"]].sum()
    outside = pbmc.loc[pbmc["method"].eq(method) & pbmc["assignment"].eq("Outside reference")]
    outside = outside.set_index("patient")["fraction"]
    comparison = pd.DataFrame({"Purified controls": reference["outside"] / reference["cells"], "PBMC": outside}).T
    comparison = comparison.reindex(columns=["1", "2"]).fillna(0)
    _patient_bars(ax, comparison, "Cells outside the opposite-patient reference", percentage=True)
    for container in ax.containers:
        ax.bar_label(container, labels=[f"{bar.get_height():.1%}" for bar in container], padding=3)
    ax.set_ylim(0, 1.13)
    ax.set_title("C  Reference coverage in the held-out patient", loc="left")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
    ax.text(0.04, 0.98, METHOD_LABELS[method], transform=ax.transAxes, va="top", fontsize=9, color="#455963")
    fig.suptitle("PBMC affinity to purified references and limits of label transfer")
    return fig
