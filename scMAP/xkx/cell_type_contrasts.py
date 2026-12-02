"""Descriptive pairwise contrasts for individual peaks in purified cell types."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle

from scMAP.xkx.spacem_figures import STYLE


def compare_cell_types(samples, targets, min_detection, min_enrichment_log2):
    pure = samples.loc[samples.cell_type.ne("PBMC")]
    threshold = 2 ** min_enrichment_log2
    records = []
    for patient, group in pure.groupby("patient"):
        pivots = {col: group.pivot(index="mz", columns="cell_type", values=col)
                  for col in ("detection", "median_tic", "median_panel_share")}
        for target in targets:
            members = ["CD4", "CD8"] if target == "T" and "T" not in pivots["detection"] else [target]
            target_vals = {k: v[members].min(axis=1) for k, v in pivots.items()}
            for other in pivots["detection"].columns.difference(members):
                frame = pd.DataFrame({"detection": target_vals["detection"]})
                for col, effect in [("median_tic", "fold_tic"), ("median_panel_share", "fold_panel")]:
                    frame[effect] = target_vals[col].div(pivots[col][other])
                frame["fold"] = frame[["fold_tic", "fold_panel"]].min(axis=1, skipna=False)
                frame["passes"] = frame.detection.ge(min_detection) & frame.fold.ge(threshold)
                records.append(frame.reset_index().assign(target=target, other=other, patient=patient))
    detail = pd.concat(records, ignore_index=True)
    comparisons = detail.groupby(["target", "mz", "other"], as_index=False).agg(
        min_fold=("fold", "min"), passes=("passes", "all"), min_detection=("detection", "min"),
        valid=("fold", lambda values: values.notna().all()))
    comparisons.loc[~comparisons.valid, "min_fold"] = np.nan
    rankings = comparisons.groupby(["target", "mz"], as_index=False).agg(
        passed=("passes", "sum"), tested=("other", "size"),
        min_detection=("min_detection", "min"), worst_fold=("min_fold", "min"),
        complete=("valid", "all"))
    rankings.loc[~rankings.complete, "worst_fold"] = np.nan
    rankings = rankings.merge(samples[["mz", "putative_lipid"]].drop_duplicates(), on="mz")
    rankings = rankings.loc[rankings.min_detection.ge(min_detection)].sort_values(
        ["target", "passed", "worst_fold", "min_detection", "mz"],
        ascending=[True, False, False, False, True])
    representatives = rankings.drop_duplicates("target").set_index("target").reindex(targets)
    return detail, comparisons, rankings, representatives


def comparison_figure(comparisons, representatives, min_enrichment_log2):
    """Show exactly which alternatives each representative peak exceeds."""
    groups = set(comparisons.other)
    columns = [k for k in ["CD4", "CD8", "B", "NK", "Monocyte"] if k in groups]
    columns += sorted(groups - set(columns))
    nrows = len(representatives)
    good, neutral, lower = "#17685f", "#eceeec", "#e8d5ca"
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8.7, 2.1 + 0.48 * nrows))
        fig.subplots_adjust(left=0.33, right=0.98, top=0.76, bottom=0.20)
        ax.set_xlim(-0.5, len(columns) + 0.55)
        ax.set_ylim(nrows - 0.5, -0.5)
        ax.set_xticks(range(len(columns) + 1), columns + ["Passed"])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=4)
        labels = []
        for i, (target, row) in enumerate(representatives.iterrows()):
            subset = comparisons.loc[comparisons.target.eq(target) & comparisons.mz.eq(row.mz)].set_index("other")
            label = f"{target}    No eligible peak"
            if pd.notna(row.mz):
                identity = row.putative_lipid if pd.notna(row.putative_lipid) else "Unassigned"
                label = f"{target}    {row.mz:.4f}   {identity}"
            labels.append(label)
            for j, kind in enumerate(columns):
                value = subset.at[kind, "min_fold"] if kind in subset.index else np.nan
                if pd.isna(value):
                    ax.text(j, i, "–", ha="center", va="center", color="#858585")
                    continue
                passed = subset.at[kind, "passes"]
                color = good if passed else lower if value < 1 else neutral
                ax.add_patch(Rectangle((j-0.49, i-0.46), 0.98, 0.92, facecolor=color, edgecolor="none"))
                label = f"{value:.2f}×" if np.isfinite(value) else "∞"
                ax.text(j, i, label, ha="center", va="center", color="white" if passed else "#342e2a",
                        weight="bold" if passed else "normal", fontsize=9)
            fraction = f"{int(row.passed)} / {int(row.tested)}" if pd.notna(row.mz) else "–"
            ax.text(len(columns), i, fraction, ha="center", va="center", weight="bold")
        ax.set_yticks(range(nrows), labels, fontsize=8.5)
        ax.spines[:].set_visible(False)
        fig.text(0.065, 0.94, "Which cell types does each peak distinguish?", weight="bold", fontsize=13)
        fig.text(0.065, 0.875, "One peak per target  |  Minimum target-to-comparator fold across both patients and both normalizations", fontsize=8.5)
        fig.legend(handles=[Patch(color=good, label=f"Pass (≥ {2**min_enrichment_log2:.3f}×)"),
                            Patch(color=neutral, label="Above or equal, below cutoff"),
                            Patch(color=lower, label="Below comparator in at least one contrast")],
                   loc="lower center", bbox_to_anchor=(0.5, 0.065), ncol=3, fontsize=8)
        fig.text(0.065, 0.035, "Rows: target, m/z and putative lipid. Columns: purified comparator. T requires both CD4 and CD8 to pass.", fontsize=8)
    return fig
