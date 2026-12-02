"""Readable multi-peak profiles and explicit source/test labels for xkx panels."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from scMAP.xkx.all_group_fingerprints import group_heatmap, select_panels
from scMAP.xkx.spacem_figures import STYLE


def select_display_panels(results):
    """When all panels fail coverage, display coverage ceilings without labelling them hits."""
    best, common = select_panels(results)
    if common is None or results.shared.any():
        return best, common
    best = results.sort_values(["min_match_all_cells", "min_advantage_detected"],
                               ascending=False, kind="stable").drop_duplicates("target")
    coverage = results.groupby("panel", sort=False).agg(
        weakest=("min_match_all_cells", "min"), average=("min_match_all_cells", "mean"),
        weakest_margin=("min_advantage_detected", "min"))
    return best, coverage.sort_values(list(coverage), ascending=False, kind="stable").index[0]


def reciprocal_heatmap(matches, groups, title):
    fig = group_heatmap(matches, groups, title)
    directions = matches[["reference_patient", "test_patient"]].drop_duplicates().sort_values("test_patient")
    for ax, row in zip(fig.axes, directions.itertuples(), strict=True):
        ax.set_title(f"Patient {row.reference_patient} reference → patient {row.test_patient} cells", fontsize=9)
    return fig


def multipeak_profiles(ratios, groups):
    rows = (len(groups) + 1) // 2
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(rows, 2, squeeze=False, figsize=(9.3, rows*2.3+1.2), sharey=True)
        for ax, target in zip(axes.flat, groups):
            sub = ratios.loc[ratios.target.eq(target)]
            for j, (p, values) in enumerate(sub.groupby("patient",sort=True)):
                x = np.arange(len(values))
                ax.plot(x,values.relative_intensity,marker=("o","s")[j],color=("#387b9b","#af6242")[j],
                        linewidth=1.2, markersize=3.6,label=f"Patient {p}")
            ax.axhline(1,color="#888888",linewidth=.5,linestyle=":",zorder=0)
            ax.set_yscale("log",base=2)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_xticks(x,[f"{mz:.4f}" for mz in values.mz],rotation=40,ha="right",fontsize=7)
            ax.set_title(target)
        for ax in list(axes.flat)[len(groups):]:
            ax.set_visible(False)
        fig.suptitle("Within-cell intensity profiles by sample group",x=.085,ha="left",fontsize=12)
        fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper right",ncol=2)
        fig.text(.012,.5,"Intensity relative to the first peak",rotation=90,va="center")
        fig.text(.085,.015,"All groups use the same peaks. The lowest m/z is set to 1. The vertical scale is shared.",fontsize=8)
        fig.subplots_adjust(left=.085,right=.98,top=.90,bottom=.12,hspace=.68,wspace=.15)
    return fig
