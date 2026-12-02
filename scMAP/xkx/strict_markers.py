"""Identify single peaks with a unique highest sample median in both patients."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from scMAP.xkx.spacem_figures import STYLE


def strict_marker_table(samples, kinds, scale):
    if scale not in {"median_tic", "median_panel_share"}:
        raise ValueError("Choose median_tic or median_panel_share.")
    pure = samples[samples.cell_type.ne("PBMC")]
    if set(kinds) != set(pure.cell_type) or len(kinds) < 2:
        raise ValueError("Include every purified cell type in the comparison.")
    records = []
    for patient, group in pure.groupby("patient"):
        med = group.pivot(index="mz", columns="cell_type", values=scale).reindex(columns=kinds)
        if med.isna().any().any():
            raise ValueError("Missing median for a patient, peak or cell type.")
        detection = group.pivot(index="mz", columns="cell_type", values="detection")
        for kind in kinds:
            others = med.drop(columns=kind)
            highest = others.max(axis=1)
            delta = med[kind] - highest
            frame = pd.DataFrame({
                "patient": patient, "target": kind, "target_median": med[kind],
                "highest_other_median": highest, "one_highest_other": others.idxmax(axis=1),
                "detection": detection[kind], "difference": delta,
                "strictly_highest": med[kind].gt(highest),
                "plot_margin": delta.div(med[kind].add(highest).replace(0, np.nan)).fillna(0),
            })
            records.append(frame.reset_index())
    detail = pd.concat(records, ignore_index=True)
    if detail.patient.nunique() != 2 or not detail.groupby(["target", "mz"]).size().eq(2).all():
        raise ValueError("Each peak and target must have measurements in both patients.")
    detail["is_marker"] = detail.groupby(["target", "mz"]).strictly_highest.transform("all")
    detail["scale"] = scale
    return detail.merge(samples[["mz", "putative_lipid"]].drop_duplicates(), on="mz", validate="many_to_one")


def strict_heatmap(detail, samples, kinds, scale):
    hits = detail.loc[detail.is_marker]
    scores = hits.groupby(["target", "mz"]).plot_margin.min().reset_index()
    order = {k: i for i, k in enumerate(kinds)}
    scores["order"] = scores.target.map(order)
    scores = scores.sort_values(["order", "plot_margin", "mz"], ascending=[True, False, True])
    n = len(scores)
    patients = sorted(detail.patient.unique())
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.8, max(3.2, 1.7 + n*0.205)), sharey=True)
        fig.subplots_adjust(left=0.44, right=0.91, bottom=0.12, top=0.88, wspace=0.10)
        fig.suptitle("Peaks ranked first in both patients", x=0.045, ha="left", fontsize=13)
        if not n:
            for ax in axes:
                ax.axis("off")
            fig.text(0.5,0.5,"No peaks meet the strict criterion", ha="center")
            return fig
        cmap = LinearSegmentedColormap.from_list("level", ["#f8f8ee", "#a4d7c4", "#438b9b", "#302449"])
        labels = samples.drop_duplicates("mz").set_index("mz").putative_lipid.fillna("Unassigned")
        for ax, patient in zip(axes, patients, strict=True):
            med = samples[samples.patient.eq(patient)].pivot(index="mz", columns="cell_type", values=scale)
            mat = med.loc[scores.mz, kinds]
            im = ax.imshow(mat.div(mat.max(axis=1), axis=0), aspect="auto", vmin=0, vmax=1,
                           interpolation="nearest", cmap=cmap)
            ax.set_xticks(range(len(kinds)), kinds, rotation=35, ha="right")
            ax.set_title(f"Patient {patient}")
            ax.tick_params(length=0)
            for j in np.flatnonzero(scores.target.ne(scores.target.shift()).to_numpy())[1:]:
                ax.axhline(j-0.5, color="white", lw=2)
        axes[0].set_yticks(range(n), [f"{r.target}    {r.mz:.4f}   {labels[r.mz]}" for r in scores.itertuples()],
                           fontsize=7.5)
        cbar=fig.colorbar(im,cax=axes[1].inset_axes([1.08, 0.23, 0.07, 0.54]))
        cbar.set_label("Median / within-patient maximum", fontsize=8)
        fig.text(0.045, 0.018, "One row per marker. Within each patient, the highest sample median is scaled to 1.", fontsize=8)
    return fig


def strict_scatter(detail, kinds):
    patients = sorted(detail.patient.unique())
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1,len(kinds), figsize=(2.0*len(kinds), 3.15), sharex=True, sharey=True,
                                squeeze=False)
        fig.subplots_adjust(left=0.085,right=0.99, top=0.75,bottom=0.28,wspace=0.17)
        for ax, kind in zip(axs[0], kinds, strict=True):
            sub = detail.loc[detail.target.eq(kind)]
            margins = sub.pivot(index="mz", columns="patient", values="plot_margin").loc[:,patients]
            mask = sub.drop_duplicates("mz").set_index("mz").is_marker.reindex(margins.index)
            ax.fill_between([0, 1], 0, 1, color="#e2f1e9", zorder=0)
            ax.axhline(0,lw=0.6,color="#787d80")
            ax.axvline(0,lw=0.6,color="#787d80")
            for show, color in [(~mask,"#949a9f"), (mask,"#12695f")]:
                ax.scatter(margins.loc[show,patients[0]], margins.loc[show,patients[1]],
                           s=13, alpha=0.72, color=color, linewidth=0, zorder=3)
            ax.set(xlim=(-1.06,1.06), ylim=(-1.06,1.06), aspect="equal", xticks=[-1,0,1], yticks=[-1,0,1])
            ax.set_title(f"{kind}\n{mask.sum()} markers", pad=7)
        axs[0,0].set_ylabel(f"Patient {patients[1]} margin")
        fig.suptitle("Does the target exceed every other purified type?", x=0.08, ha="left", fontsize=13)
        fig.text(0.53, 0.165, f"Patient {patients[0]} margin", ha="center")
        fig.text(0.08, 0.045, "Each point is one peak. Green points exceed the strongest other type in both patients. Ties lie on an axis.", fontsize=8)
    return fig
