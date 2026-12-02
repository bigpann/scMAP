"""Compact publication figures for the individual-peak and PBMC analyses."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator
import numpy as np
import pandas as pd

from scMAP.xkx.donor_profiles import relative_abundance


DOUBLE_COLUMN = 183 / 25.4
PATIENTS = ("1", "2")
PATIENT_COLOURS = ("#3e6486", "#a05b43")
INK = "#252525"
GREY = "#c6c7c4"
ACCENT = "#355e56"
CELL_TYPES = ("CD4", "CD8", "B", "NK", "Monocyte")

JOURNAL_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 6.5,
    "axes.labelsize": 6.5,
    "axes.titlesize": 7,
    "axes.titleweight": "normal",
    "axes.linewidth": 0.55,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 0,
    "ytick.minor.size": 0,
    "text.color": INK,
    "legend.fontsize": 6,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "figure.dpi": 130,
    "figure.titlesize": 7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
}


def _panel(ax, label: str, title: str):
    ax.set_title(title, loc="left", pad=6)
    ax.annotate(label, (0, 1), xycoords="axes fraction", xytext=(-18, 2),
                textcoords="offset points", fontsize=8, fontweight="bold",
                va="bottom", ha="right", annotation_clip=False, color=INK)


def _effect_legend(ax, zero_reference: bool):
    handles = [
        Line2D([], [], linestyle="", marker=marker, markersize=3.4, color=colour, label=f"Patient {patient}")
        for patient, colour, marker in zip(PATIENTS, PATIENT_COLOURS, ("o", "s"), strict=True)
    ]
    if zero_reference:
        handles.append(Line2D([], [], linestyle="", marker=">", markersize=3.5,
                              color=INK, label="Zero reference"))
    ax.legend(handles=handles, ncol=len(handles), loc="lower left", bbox_to_anchor=(-0.02, -0.40),
              handletextpad=0.3, columnspacing=0.9)


def _log_ticks(ax):
    low, high = ax.get_ylim()
    n_decades = np.floor(np.log10(high)) - np.ceil(np.log10(low)) + 1
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5) if n_decades < 3 else (1,)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))


def lipid_evidence_figure(
    shared: pd.DataFrame,
    enriched: pd.DataFrame,
    tic: pd.DataFrame,
    mz: float,
    min_enrichment: float,
    highlight_type: str,
):
    """Compare detected and enriched single peaks and show a selected peak."""
    with plt.rc_context(JOURNAL_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COLUMN, 111 / 25.4))
        fig.subplots_adjust(left=0.123, right=0.982, bottom=0.123, top=0.91, wspace=0.45, hspace=0.62)
        counts_ax, effect_ax, first_ax, second_ax = axes.ravel()
        types = ("T", *CELL_TYPES, "PBMC")
        total = shared.groupby("target").size().reindex(types, fill_value=0)
        hits = enriched.groupby("target").size().reindex(types, fill_value=0)
        y = np.arange(len(types))
        counts_ax.barh(y, total, color=GREY, height=0.72, label="Shared detection", linewidth=0)
        counts_ax.barh(y, hits, color=ACCENT, height=0.72, label="Also enriched", linewidth=0)
        for i, (n, k) in enumerate(zip(total, hits, strict=True)):
            label = str(n) if types[i] == "PBMC" else f"{k}/{n}"
            counts_ax.text(n + 0.6, i, label, va="center", fontsize=6)
        counts_ax.set(
            yticks=y, yticklabels=types, xlim=(0, max(total.max() * 1.15, 5)), xlabel="Number of peaks",
        )
        counts_ax.invert_yaxis()
        counts_ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(-0.02, -0.40),
                         handlelength=0.9, columnspacing=1.0)
        _panel(counts_ax, "a", "Shared detection and enrichment")

        picks = (
            enriched.groupby("target", sort=False).head(1).set_index("target")
            .reindex(types).dropna(subset=["mz"])
        )
        effects = picks[["log2_enrichment_panel_1", "log2_enrichment_panel_2"]].to_numpy()
        finite = effects[np.isfinite(effects)]
        top = max(0.55, float(finite.max(initial=min_enrichment)) * 1.14)
        has_zero_reference = np.isposinf(effects).any()
        for i, row in enumerate(picks.itertuples()):
            vals = [row.log2_enrichment_panel_1, row.log2_enrichment_panel_2]
            visible = np.minimum(vals, top * 0.97)
            effect_ax.plot(visible, [i, i], c="#a2a39f", lw=0.75)
            for value, original, color, marker in zip(visible, vals, PATIENT_COLOURS, ("o", "s"), strict=True):
                effect_ax.plot(value, i, marker=">" if np.isposinf(original) else marker,
                               color=color, markersize=4, linestyle="")
        effect_ax.axvline(min_enrichment, c="#727370", ls=(0, (2, 2)), lw=0.6)
        effect_ax.set(
            yticks=range(len(picks)), yticklabels=[f"{r.Index}  {r.mz:.4f}" for r in picks.itertuples()],
            xlabel="Within-patient enrichment (log₂)",
        )
        if picks.empty:
            effect_ax.set_ylim(-0.5, 0.5)
            effect_ax.text(0.5, 0.5, "No peak passed the enrichment screen",
                        ha="center", transform=effect_ax.transAxes)
        else:
            effect_ax.set_ylim(-0.45, len(picks) - 0.55)
            _effect_legend(effect_ax, has_zero_reference)
        effect_ax.set_xlim(0, top)
        effect_ax.xaxis.set_major_locator(MaxNLocator(5))
        effect_ax.invert_yaxis()
        _panel(effect_ax, "b", "Leading enriched peaks (m/z)")

        if mz is None:
            for ax in (first_ax, second_ax):
                ax.set_axis_off()
            return fig

        labels = [*CELL_TYPES, "PBMC"]
        second_ax.sharey(first_ax)
        positive_all = tic[mz].loc[lambda v: v.gt(0)] * 100
        for panel, patient, ax, color in zip(
            ("c", "d"), PATIENTS, (first_ax, second_ax), PATIENT_COLOURS, strict=True,
        ):
            values = [tic.loc[f"{kind}_{patient}", mz] for kind in labels]
            positive = [v[v.gt(0)].to_numpy() * 100 for v in values]
            box = ax.boxplot(
                positive, widths=0.55, patch_artist=True, showfliers=False, manage_ticks=False,
                boxprops={"facecolor": "white", "edgecolor": color, "linewidth": 0.75},
                medianprops={"color": color, "linewidth": 0.9},
                whiskerprops={"color": color, "linewidth": 0.65},
                capprops={"color": color, "linewidth": 0.65},
            )
            highlighted = ("CD4", "CD8") if highlight_type == "T" else (highlight_type,)
            for kind in highlighted:
                if kind in labels:
                    patch = box["boxes"][labels.index(kind)]
                    patch.set_facecolor(color)
                    patch.set_alpha(0.25)
            for i, sample in enumerate(values, start=1):
                ax.text(i, 0.035, f"{sample.gt(0).mean():.0%}", ha="center", va="bottom", fontsize=5.5,
                        transform=ax.get_xaxis_transform())
            ax.set(yscale="log", xticks=np.arange(1, len(labels) + 1), xlim=(0.5, len(labels) + 0.5))
            ax.set_xticklabels(labels, rotation=25, ha="right")
            _panel(ax, panel, f"Patient {patient}  |  m/z {mz:.4f}")
        if not positive_all.empty:
            low, high = first_ax.get_ylim()
            first_ax.set_ylim(low / 1.9, high * 1.06)
            _log_ticks(first_ax)
        first_ax.set_ylabel("TIC-normalized intensity (%)")
        second_ax.tick_params(labelleft=False)
        return fig


def patient_shift_figure(
    differences: pd.DataFrame,
    tic: pd.DataFrame,
    cell_type: str,
    mz: float,
    min_detection: float,
):
    """Show selected same-type changes and inspect one peak on both scales."""
    with plt.rc_context(JOURNAL_STYLE):
        fig = plt.figure(figsize=(DOUBLE_COLUMN, 106 / 25.4))
        grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.02],
                               left=0.117, right=0.92, bottom=0.12, top=0.91,
                               hspace=0.69, wspace=0.39)
        heatmap_ax = fig.add_subplot(grid[0, :])
        axes = [fig.add_subplot(grid[1, col]) for col in range(2)]
        eligible = differences.loc[differences["cell_type"].isin(CELL_TYPES) & differences["reported_shift"]]
        direction = eligible["log2_change_panel"].gt(0)
        picked = eligible.groupby(["cell_type", direction], sort=False).head(1)["mz"].tolist()
        masses = sorted(set(picked + ([mz] if mz is not None else [])))
        values = (
            differences.loc[differences["min_detection"].ge(min_detection)]
            .pivot(index="cell_type", columns="mz", values="log2_change_panel")
            .reindex(index=CELL_TYPES, columns=masses)
        )
        if masses:
            array = values.to_numpy(dtype=float)
            finite = np.ma.masked_invalid(array)
            limit = max(1, float(np.max(np.abs(finite)))) if finite.count() else 1
            cmap = LinearSegmentedColormap.from_list("patient_change", ["#496984", "#f5f5f0", "#a5644e"])
            cmap.set_bad("#e3e3df")
            im = heatmap_ax.imshow(finite, aspect="auto", cmap=cmap, vmin=-limit, vmax=limit)
            for i in range(len(CELL_TYPES)):
                for j in range(len(masses)):
                    value = array[i, j]
                    if np.isfinite(value):
                        heatmap_ax.text(j, i, f"{value:+.1f}", ha="center", va="center", fontsize=6,
                                        color="white" if abs(value) > limit * 0.72 else INK)
            fig.colorbar(im, ax=heatmap_ax, shrink=0.9, fraction=0.036, pad=0.02,
                         label="Median change (log₂)")
            heatmap_ax.set_xticks(range(len(masses)), [f"{value:.4f}" for value in masses])
        heatmap_ax.set_yticks(range(len(CELL_TYPES)), CELL_TYPES)
        heatmap_ax.set_xlabel("m/z")
        _panel(heatmap_ax, "a", "Patient 2 versus patient 1 · same purified cell type")

        if mz is None:
            for ax in axes:
                ax.set_axis_off()
            return fig
        peak = tic[mz]
        share = relative_abundance(tic)[mz]
        for panel, ax, values, title, ylabel in zip(
            ("b", "c"), axes, (peak, share), ("TIC-normalized", "Share of measured peaks"),
            ("TIC-normalized intensity (%)", "Measured-panel share (%)"), strict=True,
        ):
            samples = [values.loc[f"{cell_type}_{patient}"] for patient in PATIENTS]
            positives = [sample[sample.gt(0)].to_numpy() * 100 for sample in samples]
            artists = ax.boxplot(
                positives, widths=0.36, showfliers=False, patch_artist=True,
                boxprops={"facecolor": "white", "linewidth": 0.7},
                medianprops={"color": INK, "linewidth": 0.85},
                whiskerprops={"color": INK, "linewidth": 0.65},
                capprops={"color": INK, "linewidth": 0.65},
            )
            for i, (artist, color, sample) in enumerate(zip(
                artists["boxes"], PATIENT_COLOURS, samples, strict=True,
            ), start=1):
                artist.set_facecolor(color)
                artist.set_alpha(0.27)
                ax.text(i, 0.035, f"{sample.gt(0).mean():.0%} detected", fontsize=5.5,
                        ha="center", va="bottom", transform=ax.get_xaxis_transform())
            ax.set(yscale="log", xlim=(0.45, 2.55), ylabel=ylabel)
            ax.set_xticks([1, 2], [f"{cell_type}_1", f"{cell_type}_2"])
            if any(len(positive) for positive in positives):
                low, high = ax.get_ylim()
                ax.set_ylim(low / 1.85, high * 1.06)
                _log_ticks(ax)
            _panel(ax, panel, f"{title}  |  m/z {mz:.4f}")
        return fig

