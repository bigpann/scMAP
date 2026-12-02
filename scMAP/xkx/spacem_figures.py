"""Publication figures for the xkx single-peak screen."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize

from scMAP.xkx.donor_profiles import relative_abundance
from scMAP.xkx.marker_evidence import ORDER

STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65,
    "xtick.major.size": 3, "ytick.major.size": 3, "legend.frameon": False,
    "figure.facecolor": "white", "svg.fonttype": "none", "pdf.fonttype": 42,
}
INK, BLUE, LIGHT = "#30204d", "#91bdd1", "#d4d9dc"
INTENSITY = LinearSegmentedColormap.from_list("peak_abundance", ["#e1f5de", "#72ccb6", "#3b90a9", INK])


def _kinds(samples):
    present = set(samples.cell_type)
    return [k for k in ORDER if k in present and k != "PBMC"] + sorted(present - set(ORDER)) + ["PBMC"]


def _label(mz, names):
    annotation = names.get(mz)
    return f"{mz:.4f}   {annotation}" if pd.notna(annotation) and annotation else f"{mz:.4f}"


def _violins(axes, shares, samples, mz, target):
    kinds = _kinds(samples)
    members = {"CD4", "CD8"} if target == "T" else {target}
    for ax, (patient, group) in zip(axes, sorted(samples.groupby("patient")), strict=True):
        for i, kind in enumerate(kinds):
            name = group.loc[group.cell_type.eq(kind), "file"].iloc[0]
            values = shares.loc[name, mz].to_numpy() * 100
            if np.ptp(values) > 0:
                violin = ax.violinplot(values, positions=[i], widths=0.78, showextrema=False)
                body = violin["bodies"][0]
                body.set_facecolor(INK if kind in members else LIGHT if kind == "PBMC" else BLUE)
                body.set_edgecolor("#30323b")
                body.set_linewidth(0.55)
                body.set_alpha(1)
            q1, med, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            ax.vlines(i, q1, q3, color="#252133", lw=2.3)
            ax.scatter(i, med, s=12, color="white", edgecolor="#252133", linewidth=0.5, zorder=4)
        ax.axvline(len(kinds) - 1.5, ls=":", color="#888888", lw=0.7)
        ax.set_title(f"Patient {patient}", pad=5)
        ax.set_xticks(range(len(kinds)), kinds, rotation=30, ha="right")
        for tick in ax.get_xticklabels():
            if tick.get_text() in members:
                tick.set_fontweight("bold")
    axes[0].set_ylabel("Peak abundance (% of panel)")
    axes[0].set_ylim(bottom=-0.025 * max(axes[0].get_ylim()[1], 0.01))
    axes[1].tick_params(labelleft=False)


def profile_figure(tic, samples, mz, target):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.3, 3.4))
        _violins(axes, relative_abundance(tic), samples, mz, target)
        names = samples.drop_duplicates("mz").set_index("mz").putative_lipid
        fig.suptitle("m/z " + _label(mz, names), x=0.1, ha="left", fontsize=11)
        fig.subplots_adjust(left=0.1, right=0.98, top=0.80, bottom=0.23, wspace=0.17)
        fig.text(0.1, 0.015, "White dot, median; black line, interquartile range. All cells included.", fontsize=7)
    return fig


def marker_plate(tic, samples, screen, target, mz, max_peaks=12):
    """Combine detection and descriptive within-patient intensity with full cell distributions."""
    hits = screen.loc[screen.target.eq(target) & screen.both_pass].copy()
    hits["margin"] = hits[["fold_tic", "fold_panel"]].min(axis=1)
    ranked = hits.groupby("mz").margin.min().sort_values(ascending=False, kind="stable")
    peaks = list(ranked.index[:max_peaks])
    if mz not in peaks:
        peaks = peaks[:max_peaks - 1] + [mz]
    shares = relative_abundance(tic)
    means = shares[peaks].groupby(level="file").mean()
    detection = tic[peaks].gt(0).groupby(level="file").mean()
    names = samples.drop_duplicates("mz").set_index("mz").putative_lipid
    kinds = _kinds(samples)
    patients = sorted(samples.patient.unique())
    n = len(kinds)
    rows = np.arange(len(peaks))
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(8.9, 4.25 + 0.215 * max(6, len(peaks))))
        outer = fig.add_gridspec(2, 1, height_ratios=[0.85 + 0.205 * max(6, len(peaks)), 1.7],
                                 left=0.085, right=0.98, bottom=0.11, top=0.91, hspace=0.7)
        upper = outer[0].subgridspec(1, 3, width_ratios=[1.75, 4.3, 1.12], wspace=0.12)
        ax = fig.add_subplot(upper[1])
        for i, patient in enumerate(patients):
            sg = samples.loc[samples.patient.eq(patient)].drop_duplicates("cell_type").set_index("cell_type")
            files = sg.loc[kinds, "file"]
            m = means.loc[files].T.to_numpy()
            span = np.ptp(m, axis=1, keepdims=True)
            scaled = np.divide(m - m.min(axis=1, keepdims=True), span,
                               out=np.zeros_like(m), where=span > 0)
            x, y = np.meshgrid(np.arange(n) + i * (n + 0.7), rows)
            dots = ax.scatter(x.ravel(), y.ravel(), s=128*detection.loc[files].T.to_numpy().ravel(),
                              c=scaled.ravel(), cmap=INTENSITY, norm=Normalize(0, 1),
                              edgecolors="#51676c", linewidths=0.38)
            ax.text((i + 0.5)/2, 1.025, f"Patient {patient}", transform=ax.transAxes, ha="center")
        ax.axvline(n - 0.15, color="#aaaaaa", lw=0.65)
        ax.set_xticks([j + i*(n+0.7) for i in range(2) for j in range(n)],
                      kinds*2, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticks(rows, [_label(p, names) for p in peaks], fontsize=7.5)
        ax.get_yticklabels()[peaks.index(mz)].set_fontweight("bold")
        ax.set_ylim(len(peaks)-0.4, -0.65)
        ax.set_xlim(-0.6, 2*n+0.3)
        ax.tick_params(length=0, pad=3)
        ax.spines[["top", "right"]].set_visible(True)
        key = fig.add_subplot(upper[2])
        key.set_axis_off()
        key.text(0.03, 0.94, "Cells detected", transform=key.transAxes, va="top", fontsize=8)
        for j, f in enumerate([0.25, 0.50, 1.0]):
            y = 0.81 - j * 0.13
            key.scatter(0.14, y, s=128*f, color="#787d84", transform=key.transAxes)
            key.text(0.32, y, f"{f:.0%}", transform=key.transAxes, va="center", fontsize=7.5)
        key.text(0.03, 0.34, "Mean abundance\n(within patient)", transform=key.transAxes, va="top", fontsize=7.5)
        bar = fig.colorbar(dots, cax=key.inset_axes([0.05, 0.13, 0.87, 0.052]), orientation="horizontal")
        bar.set_ticks([0, 1], labels=["Low", "High"])
        bar.ax.tick_params(labelsize=7, length=2)
        lower = outer[1].subgridspec(1, 2, wspace=0.15)
        left = fig.add_subplot(lower[0])
        right = fig.add_subplot(lower[1], sharey=left)
        _violins((left, right), shares, samples, mz, target)
        fig.text(0.025, 0.96, "A", weight="bold", fontsize=13)
        fig.text(0.085, 0.96, f"Single-peak profiles across cell types   |   {target}", fontsize=10)
        panel_top = left.get_position().y1 + 0.065
        fig.text(0.025, panel_top, "B", weight="bold", fontsize=13)
        fig.text(0.085, panel_top, "m/z " + _label(mz, names), fontsize=10)
        fig.text(0.085, 0.012, "Violin width shows cell density. White dot, median; black line, interquartile range.", fontsize=7)
    return fig


def screen_figure(counts, n_peaks):
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(7.6, 2.65))
        for i, (axis, col, title) in enumerate(zip(axs, counts, ["Shared detection", "Above median reference",
                                                                 "Above strongest reference"], strict=True)):
            axis.barh(counts.index, counts[col], height=0.62, color=[LIGHT, BLUE, INK][i])
            for j, value in enumerate(counts[col]):
                axis.text(value + 0.5, j, str(value), va="center", fontsize=7.5)
            axis.set_title(title)
            axis.set_xlabel("Number of peaks")
            axis.text(-0.03, 1.13, "ABC"[i], transform=axis.transAxes, weight="bold", fontsize=11)
        axs[0].invert_yaxis()
        axs[0].set_xlim(0, max(4, counts.max().max()*1.15))
        fig.suptitle(f"Marker selection across {n_peaks} measured peaks", x=0.105, ha="left", fontsize=11)
        fig.subplots_adjust(left=0.105, right=0.98, bottom=0.18, top=0.70, wspace=0.17)
    return fig


def patient_change_figure(changes, kind):
    picked = changes.loc[changes.cell_type.eq(kind) & changes.reported_shift].sort_values("log2_change_panel")
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.1, max(3.0, 1.9 + 0.27*len(picked))))
        y = np.arange(len(picked))
        ax.axvline(0, color="#777777", lw=0.7, ls="--")
        ax.hlines(y, picked.log2_change_panel, picked.log2_change_tic, color="#b9babc", lw=0.9)
        ax.scatter(picked.log2_change_panel, y, s=25, c=INK, label="Measured-panel abundance", zorder=3)
        ax.scatter(picked.log2_change_tic, y, s=25, c="#368a9e", marker="x", label="TIC-normalized intensity", zorder=4)
        ax.set_yticks(y, [f"{v:.4f}" for v in picked.mz])
        if picked.empty:
            ax.text(0.5, 0.5, "No peaks met the criteria", ha="center", transform=ax.transAxes)
        ax.invert_yaxis()
        ax.set_xlabel("Change in median abundance, patient 2 vs patient 1 (log2 fold change)")
        ax.set_ylabel("m/z")
        ax.set_title(f"Between-patient differences in {kind} cells", loc="left", fontsize=11)
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2)
        fig.subplots_adjust(left=0.14, right=0.98, bottom=0.24, top=0.87)
    return fig
