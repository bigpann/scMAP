"""Sample-level lipid patterns and single-cell distributions in purified subtypes."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from scMAP.xkx.spacem_figures import STYLE


def subtype_profiles(samples, shared, kinds, peaks_per_type=3):
    if not isinstance(peaks_per_type, int) or peaks_per_type < 1:
        raise ValueError("peaks_per_type must be a positive integer.")
    pool = shared.loc[shared.target.isin(kinds)].sort_values(
        ["min_log2_enrichment", "min_detection", "mz"], ascending=[False, False, True])
    selection = pd.concat([pool.loc[pool.target.eq(k)].head(peaks_per_type) for k in kinds])
    sources = selection.groupby("mz", sort=False).target.agg(" / ".join)
    design = samples.loc[samples.cell_type.isin(kinds), ["file", "cell_type", "patient"]].drop_duplicates()
    design = pd.concat([design.loc[design.cell_type.eq(k)].sort_values("patient") for k in kinds])
    medians = samples.pivot(index="mz", columns="file", values="median_panel_share")
    values = medians.loc[sources.index, design.file] * 100
    return selection, sources, design, values


def abundance_heatmap(selection, sources, design, values):
    cmap = LinearSegmentedColormap.from_list("abundance", ["#faf8f0", "#a5d8c3", "#408f9d", "#282650"])
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8.35, max(3.4, 1.6 + 0.275 * len(values))))
        fig.subplots_adjust(left=0.43, right=0.89, top=0.86, bottom=0.14)
        if values.empty:
            ax.axis("off")
            ax.text(0.5, 0.5, "No peaks meet the detection criterion", ha="center")
            return fig
        peak_max = values.max(axis=1)
        rel = values.div(peak_max.where(peak_max.gt(0)), axis=0)
        grid = ax.imshow(rel, aspect="auto", interpolation="nearest", vmin=0, vmax=1, cmap=cmap)
        names = selection.drop_duplicates("mz").set_index("mz").putative_lipid.fillna("Unassigned")
        ax.set_yticks(range(len(values)), [f"{sources[m]}    {m:.4f}   {names[m]}" for m in values.index])
        ax.set_xticks(range(len(design)), [f"P{p}" for p in design.patient])
        ax.tick_params(length=0, pad=5)
        for kind in design.cell_type.unique():
            pos = np.flatnonzero(design.cell_type.eq(kind))
            ax.text(pos.mean(), 1.02, kind, transform=ax.get_xaxis_transform(), ha="center", va="bottom")
            if pos[0]:
                ax.axvline(pos[0]-0.5, color="white", lw=2.3)
        bar = fig.colorbar(grid, cax=ax.inset_axes([1.035, 0.18, 0.035, 0.60]))
        bar.set_ticks([0, 0.5, 1])
        bar.set_label("Fraction of peak maximum")
        fig.suptitle("Lipid profiles of purified cell subtypes", x=0.035, ha="left", fontsize=13)
        fig.text(0.035, 0.025, "Rows: selection group, m/z and putative lipid. P1 and P2: patients. Color: sample median scaled per peak.", fontsize=8)
    return fig


def subtype_effects(samples, first, second, min_detection, min_log2):
    if first == second:
        raise ValueError("Choose two different purified cell types.")
    records = []
    for patient, group in samples.groupby("patient", sort=True):
        indexed = group.set_index(["cell_type", "mz"])
        a, b = indexed.loc[first], indexed.loc[second]
        out = a[["putative_lipid"]].copy()
        out["patient"] = patient
        out["delta_pp"] = 100 * (a.median_panel_share - b.median_panel_share)
        for column in ["median_panel_share", "median_tic"]:
            with np.errstate(divide="ignore", invalid="ignore"):
                out["log2_" + column] = np.log2(a[column].div(b[column]))
        effects = out[["log2_median_panel_share", "log2_median_tic"]]
        out["first_higher"] = effects.ge(min_log2).all(axis=1) & a.detection.ge(min_detection)
        out["second_higher"] = effects.le(-min_log2).all(axis=1) & b.detection.ge(min_detection)
        records.append(out.reset_index())
    detail = pd.concat(records, ignore_index=True)
    flags = detail.groupby("mz")[["first_higher", "second_higher"]].all()
    flags["direction"] = np.select([flags.first_higher, flags.second_higher], [first, second], default="Other")
    return detail.join(flags.direction, on="mz")


def effect_scatter(detail, first, second):
    data = detail.pivot(index="mz", columns="patient", values="delta_pp")
    x, y = data.iloc[:, 0], data.iloc[:, 1]
    direction = detail.drop_duplicates("mz").set_index("mz").direction.reindex(x.index)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.1, 4.8))
        fig.subplots_adjust(left=0.16, right=0.96, bottom=0.24, top=0.87)
        ax.axhline(0, color="#838689", lw=0.7)
        ax.axvline(0, color="#838689", lw=0.7)
        for tag, color in [("Other", "#999da1"), (first, "#00796e"), (second, "#ad5732")]:
            sel = direction.eq(tag)
            if sel.any():
                ax.scatter(x[sel], y[sel], s=23 if tag=="Other" else 60, color=color, alpha=0.8,
                           edgecolor="white", linewidth=0.4, label=f"{tag} ({sel.sum()})")
        distance = np.hypot(x, y)
        prominent = list(distance[direction.ne("Other")].nlargest(2).index)
        extreme = distance.nlargest(3).index
        for i, mz in enumerate(dict.fromkeys([*prominent, *extreme])):
            offset = (4, 7) if i % 2 == 0 else (0, -12)
            ax.annotate(f"{mz:.4f}", (x[mz], y[mz]), xytext=offset, textcoords="offset points", fontsize=8)
        lim = max(abs(data.to_numpy()).max() * 1.25, 0.02)
        ax.set(xlim=(-lim,lim), ylim=(-lim,lim), aspect="equal",
               xlabel=f"Patient {data.columns[0]}  ·  {first} minus {second} (pp)",
               ylabel=f"Patient {data.columns[1]}  ·  {first} minus {second} (pp)")
        ax.set_title(f"{first} vs {second} across {len(x)} lipid peaks", fontsize=12, pad=10)
        at_origin = data.eq(0).all(axis=1).sum()
        if at_origin > 1:
            ax.text(0.035, 0.96, f"{at_origin} peaks at (0, 0)", transform=ax.transAxes, va="top", fontsize=8)
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5,0.06), ncol=3)
        fig.text(0.5, 0.02, "pp = percentage points of measured-panel abundance. Each dot is one m/z.", ha="center", fontsize=8)
    return fig


def cell_scatter(tic, samples, kinds, mz):
    share = 100 * tic[mz] / tic.sum(axis=1)
    colors = ["#4076a3", "#b36a39", "#6e568e", "#33887e", "#777b86"]
    rng = np.random.default_rng(42)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.6,3.8))
        fig.subplots_adjust(left=0.1, right=0.98, bottom=0.21, top=0.78, wspace=0.09)
        for ax, (patient, group) in zip(axes, samples.groupby("patient"), strict=True):
            for i, k in enumerate(kinds):
                name = group.loc[group.cell_type.eq(k), "file"].iloc[0]
                v = share.loc[name].to_numpy()
                ax.scatter(i + rng.uniform(-0.28,0.28,len(v)), v, s=3, alpha=0.23,
                           color=colors[i%len(colors)], linewidth=0, rasterized=True)
                ax.hlines(np.median(v), i-0.31, i+0.31, color="#161819", linewidth=1.6)
            ax.set_xticks(range(len(kinds)), kinds, rotation=20, ha="right")
            ax.set_title(f"Patient {patient}")
        axes[0].set_ylabel("Peak abundance (% of measured panel)")
        name = samples.loc[samples.mz.eq(mz),"putative_lipid"].dropna()
        fig.suptitle(f"Single-cell distribution of m/z {mz:.4f}   {name.iloc[0] if len(name) else ''}", x=0.1, ha="left", fontsize=12)
        fig.text(0.1,0.02,"Each point is one cell. Horizontal bars show sample medians, including zeros.", fontsize=8)
    return fig
