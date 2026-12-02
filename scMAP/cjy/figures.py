"""Static figures for the CJY notebook, with consistent categorical colours."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap


GROUP_COLORS = ["#427C91", "#C07755", "#69876B"]
STYLE = {"font.family": "sans-serif", "font.size": 8, "axes.titlesize": 9,
         "axes.linewidth": 0.65, "svg.fonttype": "none", "axes.spines.top": False,
         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300}


def _save(fig, folder, stem, show):
    for ext in ("png", "svg"):
        fig.savefig(folder / f"{stem}.{ext}", bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)


def _feature_label(mz, names):
    name = names[mz]
    if len(name) > 35:
        name = "Multiple assignments"
    return f"{name}  ({mz:.4f})" if name else f"m/z {mz:.4f}"


def _profiles(matrix, labels, ranking, names, ax):
    selected = ranking.loc[ranking.candidate.eq(True)].groupby("label").head(4)
    features = selected.mz.drop_duplicates().tolist()
    if not features:
        ax.text(0.5, 0.5, "No enriched features", ha="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    means = matrix[features].groupby(labels).mean().T
    std = means.std(axis=1, ddof=0).replace(0, np.nan)
    z = means.sub(means.mean(axis=1), axis=0).div(std, axis=0)
    z.index = [_feature_label(m, names) for m in features]
    cmap = LinearSegmentedColormap.from_list("abundance", ["#386989", "#FAF9F5", "#AB5143"])
    sns.heatmap(z, ax=ax, cmap=cmap, center=0, vmin=-2, vmax=2, linewidths=0.4,
                yticklabels=True, cbar_kws={"label": "Row z-score", "shrink": 0.7})
    ax.set(xlabel="", ylabel="")
    ax.tick_params(axis="both", length=0, labelrotation=0)


def _all_feature_heatmap(matrix, groups, folder, show):
    # Keep the full exported feature space, including constant and low-prevalence peaks.
    counts = groups.value_counts(sort=False)
    order = np.concatenate([np.flatnonzero(groups.eq(group)) for group in counts.index])
    signal = np.log1p(matrix.sort_index(axis=1).iloc[order].T)
    centered = signal.sub(signal.mean(axis=1), axis=0)
    sd = signal.std(axis=1, ddof=0).where(signal.max(axis=1) > signal.min(axis=1))
    z = centered.div(sd, axis=0).fillna(0)

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("cell_signal", ["#386989", "#FAF9F5", "#AB5143"])
    heatmap = ax.imshow(z, aspect="auto", interpolation="nearest", cmap=cmap, vmin=-2, vmax=2)
    ends = counts.cumsum().to_numpy()
    starts = ends - counts.to_numpy()
    ax.set_xticks((starts + ends - 1) / 2, [f"{g}  (n={n})" for g, n in counts.items()])
    ax.xaxis.tick_top()
    for label, color in zip(ax.get_xticklabels(), GROUP_COLORS):
        label.set_color(color)
    for edge in ends[:-1]:
        ax.axvline(edge - 0.5, color="white", linewidth=1)
    ticks = np.unique(np.append(np.arange(0, len(z), max(1, len(z)//13)), len(z)-1))
    ax.set_yticks(ticks, [f"{mz:.4f}" for mz in z.index[ticks]])
    ax.set(ylabel=f"m/z ({len(z)} features)", xlabel="Cell events in file order")
    ax.tick_params(length=0)
    fig.colorbar(heatmap, ax=ax, shrink=0.55, extend="both", label="Within-feature z-score")
    _save(fig, folder, "03_all_features_heatmap", show)


def plot_assessment(qc, matrix, cells, groups, rankings, names, norm, folder, show, variance):
    with plt.rc_context(STYLE):
        palette = dict(zip(groups.unique(), GROUP_COLORS))
        cluster_palette = dict(zip(sorted(cells.cluster.unique()),
                                   sns.color_palette("colorblind", cells.cluster.nunique())))
        fig, axes = plt.subplots(1, 3, figsize=(8, 2.65), layout="constrained")
        data = qc.reset_index()
        counts = data.groupby("group").size()
        axes[0].bar(counts.index, counts, color=[palette[g] for g in counts.index], width=0.6)
        for container in axes[0].containers:
            axes[0].bar_label(container, fontsize=8)
        axes[0].margins(y=0.17)
        axes[0].set_ylabel("Exported cells")
        for ax, key, title in zip(axes[1:], ["detected", "dominant_fraction"],
                                  ["Detected features per cell", "Largest peak / panel signal"]):
            sns.boxplot(data=data, x="group", y=key, hue="group", palette=palette,
                        ax=ax, legend=False, showfliers=False, width=0.5, linewidth=0.85)
            for i, g in enumerate(counts.index):
                values = data.loc[data.group.eq(g), key]
                jitter = np.random.default_rng(7+i).uniform(-0.19, 0.19, len(values))
                ax.scatter(i+jitter, values, s=3, alpha=0.24, color="#303030", linewidths=0)
            ax.set(xlabel="", ylabel=title)
        _save(fig, folder, "01_quality", show)

        fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.1), layout="constrained")
        coords = cells.reset_index().sample(frac=1, random_state=0)
        for ax, (x, y, hue, colors) in zip(axes, [
            ("PC1", "PC2", "group", palette), ("UMAP_1", "UMAP_2", "group", palette),
            ("UMAP_1", "UMAP_2", "cluster", cluster_palette)
        ]):
            sns.scatterplot(data=coords, x=x, y=y, hue=hue, hue_order=list(colors),
                            palette=colors, s=10, alpha=0.75, linewidth=0, ax=ax)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=3,
                      handletextpad=0.1, columnspacing=0.6, fontsize=7, markerscale=0.7)
            if x == "PC1":
                ax.set(xlabel=f"PC1 ({variance[0]:.1%})", ylabel=f"PC2 ({variance[1]:.1%})")
            else:
                ax.set(xlabel="UMAP 1", ylabel="UMAP 2")
        _save(fig, folder, "02_embeddings", show)
        _all_feature_heatmap(matrix, groups, folder, show)

        for key, labels in [("group", groups), ("cluster", cells.cluster)]:
            ranks = rankings[key]
            n = ranks.loc[ranks.candidate.eq(True)].groupby("label").head(4).mz.nunique()
            fig, ax = plt.subplots(figsize=(max(5.6, 3.7+0.48*labels.nunique()),
                                            max(2.7, 1+0.25*n)), layout="constrained")
            _profiles(matrix, labels, ranks, names, ax)
            ax.set_title(f"Candidate features by {key}", loc="left")
            _save(fig, folder, f"03_{key}_heatmap", show)

        selected = rankings["group"].query("candidate").groupby("label").head(1)
        features = selected.mz.drop_duplicates().tolist()
        fig, axes = plt.subplots(1, max(1, len(features)), squeeze=False,
                                 figsize=(max(3, 2.8*len(features)), 2.9), layout="constrained")
        if not features:
            axes[0, 0].text(0.1, 0.5, "No enriched group features")
            axes[0, 0].set_axis_off()
        for ax, mz in zip(axes.flat, features):
            values = matrix[mz].rename("intensity").reset_index()
            sns.violinplot(data=values, x="group", y="intensity", hue="group", palette=palette,
                           ax=ax, inner="quart", cut=0, linewidth=0.8, legend=False)
            ax.set(xlabel="", ylabel=f"{norm.upper()}-normalized intensity")
            ax.set_title(_feature_label(mz, names), fontsize=8)
        _save(fig, folder, "04_group_violins", show)
