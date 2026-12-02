"""Within-patient evidence for candidate single-ion markers in the xkx export."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from scMAP.xkx.donor_profiles import relative_abundance


STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "axes.unicode_minus": False, "pdf.fonttype": 42,
    "svg.fonttype": "none", "figure.facecolor": "white", "legend.frameon": False,
}
GREEN = "#17665b"
RUST = "#aa5131"
GRAY = "#767b80"
ORDER = ["CD4", "CD8", "B", "NK", "Monocyte", "PBMC"]


def strongest_alternative(samples, min_detection, min_log2):
    """Compare a peak to the highest other purified type in the same patient."""
    pure = samples.loc[samples.cell_type.ne("PBMC")]
    members = {kind: [kind] for kind in pure.cell_type.unique()}
    if "T" not in members and {"CD4", "CD8"} <= members.keys():
        members["T"] = ["CD4", "CD8"]
    rows = []
    for patient, group in pure.groupby("patient"):
        matrices = {measure: group.pivot(index="mz", columns="cell_type", values=column)
                    for measure, column in [("tic", "median_tic"), ("panel", "median_panel_share")]}
        detection = group.pivot(index="mz", columns="cell_type", values="detection")
        for target, cell_types in members.items():
            record = pd.DataFrame(index=detection.index)
            record["target"] = target
            record["patient"] = patient
            record["detection"] = detection[cell_types].min(axis=1)
            for measure, matrix in matrices.items():
                others = matrix.drop(columns=cell_types)
                baseline = others.max(axis=1)
                signal = matrix[cell_types].min(axis=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    record[f"fold_{measure}"] = signal / baseline
                record[f"highest_other_{measure}"] = others.idxmax(axis=1).where(baseline.gt(0))
            record["passes"] = (record.detection.ge(min_detection)
                                & record[["fold_tic", "fold_panel"]].ge(2**min_log2).all(axis=1))
            rows.append(record.reset_index())
    evidence = pd.concat(rows, ignore_index=True).merge(
        samples[["mz", "putative_lipid"]].drop_duplicates(), on="mz", validate="many_to_one")
    evidence["both_pass"] = evidence.groupby(["target", "mz"]).passes.transform("all")
    return evidence


def profile_figure(tic, samples, mz, target):
    """Show every sample median and interquartile range on one linear scale."""
    sub = samples.loc[samples.mz.eq(mz)]
    measured = relative_abundance(tic)[mz].mul(100)
    quartiles = measured.groupby(level="file").quantile([0.25, 0.50, 0.75]).unstack()
    kinds = [kind for kind in ORDER if kind in set(sub.cell_type)]
    kinds += sorted(set(sub.cell_type) - set(kinds))
    members = {"CD4", "CD8"} if target == "T" else {target}
    names = sub.putative_lipid.dropna()
    identity = names.iloc[0] if len(names) else "尚无脂质注释"
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.65), sharex=True, sharey=True)
        for ax, (patient, single) in zip(axes, sorted(sub.groupby("patient")), strict=True):
            for y, kind in enumerate(kinds):
                row = single.loc[single.cell_type.eq(kind)].iloc[0]
                lo, mid, hi = quartiles.loc[row.file]
                color = GREEN if kind in members else GRAY
                if kind in members:
                    ax.axhspan(y - 0.38, y + 0.38, color="#e6f1ec", zorder=0)
                if kind == "PBMC":
                    ax.axhline(y - 0.5, lw=0.65, ls=":", color=GRAY)
                ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
                ax.scatter(mid, y, marker="D" if kind in members else "o", s=33,
                           color=color, edgecolor="white", linewidth=0.6, zorder=3)
                ax.annotate(f"{mid:.2f}", (mid, y), xytext=(0, 6), textcoords="offset points",
                            ha="center", color=color, fontsize=8)
            ax.set_title(f"病人 {patient}", loc="left", fontsize=11)
            ax.set_xlabel("该峰占已测峰总强度（%）")
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
        axes[0].set_yticks(range(len(kinds)), kinds)
        axes[0].set_ylim(len(kinds)-0.45, -0.70)
        axes[0].set_xlim(left=-0.025 * max(quartiles[0.75].max(), 0.1))
        fig.suptitle(f"m/z {mz:.4f}   ·   {identity}", x=0.13, ha="left", fontsize=14)
        fig.subplots_adjust(left=0.13, right=0.97, top=0.78, bottom=0.22, wspace=0.12)
        fig.text(0.13, 0.025, "点和数字为全部细胞的中位数，线为中间 50% 的细胞。虚线下方为混合 PBMC 样本。", fontsize=8)
    return fig


def screen_figure(counts, n_peaks):
    """Trace the same set of peaks through three nested selection criteria."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(8.0, 3.4), sharey=True, sharex=True)
        headings = ["两位病人均检出", "均高于其他类型中位水平", "均高于最强其他类型"]
        for i, (ax, column, title) in enumerate(zip(axes, counts.columns, headings, strict=True)):
            vals = counts[column]
            y = np.arange(len(vals))
            ax.barh(y, vals, height=0.48, color=[GRAY, "#89aaa1", GREEN][i])
            for j, val in enumerate(vals):
                ax.text(val + 0.55, j, str(int(val)), va="center", fontsize=9)
            ax.set_title(title, loc="left", fontsize=10)
            ax.set_xlabel("单峰数")
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
        axes[0].set_yticks(y, counts.index)
        axes[0].invert_yaxis()
        axes[0].set_xlim(0, max(float(counts.max().max()) * 1.17, 4))
        fig.suptitle(f"从 {n_peaks} 个实测峰到细胞类型候选 marker", x=0.13,
                     ha="left", fontsize=14)
        fig.subplots_adjust(left=0.13, right=0.98, bottom=0.18, top=0.77, wspace=0.16)
    return fig


def patient_change_figure(changes, kind):
    """Show signed same-type changes and their dependence on normalization."""
    picked = changes.loc[changes.cell_type.eq(kind) & changes.reported_shift].sort_values("log2_change_panel")
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.8, max(2.7, 1.65 + 0.34 * len(picked))))
        ax.axvline(0, color=GRAY, lw=0.8, ls="--")
        for y, row in enumerate(picked.itertuples()):
            ax.plot([row.log2_change_panel, row.log2_change_tic], [y, y], color="#bbbbbb", lw=1)
            ax.scatter(row.log2_change_panel, y, c=GREEN, s=35, zorder=3)
            ax.scatter(row.log2_change_tic, y, c=RUST, marker="x", s=30, zorder=4)
        ax.set_yticks(range(len(picked)), [f"{v:.4f}" for v in picked.mz])
        if picked.empty:
            ax.text(0.5, 0.5, "当前门槛下无差异峰", ha="center", transform=ax.transAxes)
        ax.invert_yaxis()
        ax.set_title(f"{kind} 细胞内，哪些峰在两份样本间发生变化？", loc="left", fontsize=13, pad=15)
        ax.set_xlabel("病人 2 / 病人 1 的中位强度变化（log2）")
        ax.set_ylabel("m/z")
        ax.legend(handles=[Line2D([], [], ls="", marker="o", color=GREEN, label="占已测峰总强度"),
                           Line2D([], [], ls="", marker="x", color=RUST, label="TIC 归一化强度")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        fig.subplots_adjust(left=0.15, right=0.96, top=0.85, bottom=0.30)
    return fig
