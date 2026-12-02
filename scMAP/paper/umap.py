"""UMAP of the normalized single-cell matrix, colored by file and by cluster."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from scMAP.method.graph_cluster import build_knn_graph, louvain_clusters
from scMAP.method.umap_reducer import run_umap
from scMAP.plot.io import load_merged_norm, load_selected_per_file_norm
from scMAP.plot.stats import log_transform
from scMAP.paper.heatmap import match_lipid_table

__all__ = ["plot_group_cluster_bars", "plot_norm_umap"]


def _prepare_matrix(
    matrix: pd.DataFrame,
    *,
    log2: bool,
    scale: bool,
) -> pd.DataFrame:
    work = log_transform(matrix) if log2 else matrix.astype(float)
    values = work.to_numpy(dtype=float, copy=True)
    if scale:
        values = StandardScaler().fit_transform(values)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    return pd.DataFrame(values, index=work.index, columns=work.columns)


def _pca_frame(matrix: pd.DataFrame, n_pcs: int, random_state: int) -> pd.DataFrame:
    max_pcs = min(matrix.shape[0] - 1, matrix.shape[1])
    if max_pcs < 2:
        raise ValueError(f"Need at least 2 PCs, got room for {max_pcs}.")
    n_keep = min(int(n_pcs), max_pcs)
    if n_keep < 2:
        raise ValueError(f"n_pcs must be >= 2, got {n_pcs}.")
    model = PCA(n_components=n_keep, random_state=random_state)
    scores = model.fit_transform(matrix.to_numpy(dtype=float))
    columns = [f"PC{i + 1}" for i in range(n_keep)]
    print(
        f"PCA: {n_keep} components, "
        f"variance explained {100 * float(model.explained_variance_ratio_.sum()):.1f}%"
    )
    return pd.DataFrame(scores, index=matrix.index, columns=columns)


def _match_feature_mz(columns: pd.Index, feature_mz, tol: float) -> tuple[list, list[float]]:
    cols = np.asarray([float(col) for col in columns], dtype=float)
    matched: list = []
    missing: list[float] = []
    used: set[int] = set()
    for mz in feature_mz:
        dist = np.abs(cols - float(mz))
        nearest = int(np.argmin(dist))
        if dist[nearest] > tol or nearest in used:
            missing.append(float(mz))
            continue
        used.add(nearest)
        matched.append(columns[nearest])
    return matched, missing


def _scatter_labels(
    ax,
    embedding: pd.DataFrame,
    labels: pd.Series,
    title: str,
    point_size: float,
    label_order: list[str] | None = None,
) -> None:
    order = list(label_order) if label_order is not None else list(dict.fromkeys(labels.astype(str)))
    cmap = plt.get_cmap("tab10" if len(order) <= 10 else "tab20")
    xy = embedding[["UMAP_1", "UMAP_2"]]
    for i, label in enumerate(order):
        mask = labels.astype(str).to_numpy() == label
        ax.scatter(
            xy.to_numpy()[mask, 0],
            xy.to_numpy()[mask, 1],
            s=point_size,
            c=[cmap(i % cmap.N)],
            label=label,
            linewidths=0,
            alpha=0.85,
        )
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.legend(
        frameon=False,
        fontsize=8,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        markerscale=2,
    )
    ax.spines[["top", "right"]].set_visible(False)


def _feature_colors(values: np.ndarray) -> np.ndarray:
    """log2 of normalized intensity, with a per-feature half-min offset."""
    values = np.asarray(values, dtype=float)
    positive = values[np.isfinite(values) & (values > 0)]
    offset = float(positive.min() / 2.0) if positive.size else 1e-12
    logged = np.log2(np.nan_to_num(values, nan=0.0) + offset)
    return np.nan_to_num(logged, nan=float(np.nanmin(logged)), posinf=0.0, neginf=0.0)


def _scatter_features(
    embedding: pd.DataFrame,
    matrix: pd.DataFrame,
    columns: list,
    *,
    norm: str,
    point_size: float,
    save: str | Path | None,
    show: bool,
    dpi: int,
    feature_names: pd.Series | None = None,
) -> None:
    xy = embedding[["UMAP_1", "UMAP_2"]].to_numpy(dtype=float)
    n = len(columns)
    ncols = min(5, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.15 * nrows), squeeze=False)
    for ax, column in zip(axes.ravel(), columns):
        color = _feature_colors(matrix.loc[embedding.index, column].to_numpy(dtype=float))
        order = np.argsort(color)
        points = ax.scatter(
            xy[order, 0],
            xy[order, 1],
            c=color[order],
            cmap="jet",
            s=point_size,
            linewidths=0,
        )
        label = f"m/z {float(column):.4f}"
        if feature_names is not None:
            label = f"{feature_names[column]}\n{label}"
            points.set_rasterized(True)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.spines[["top", "right"]].set_visible(False)
        bar = fig.colorbar(points, ax=ax, fraction=0.046, pad=0.04)
        bar.set_label("log2 signal fraction" if norm == "sum" else "log2 intensity", fontsize=8)
        bar.ax.tick_params(labelsize=7)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(f"UMAP feature intensity ({norm})", fontsize=13)
    fig.tight_layout()
    if save is not None:
        save = Path(save)
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
        print(f"saved: {save}")
    if show:
        plt.show()
    plt.close(fig)


def plot_norm_umap(
    output_dir: str | Path,
    *,
    norm: str,
    group_map: dict[str, str] | None = None,
    n_pcs: int = 20,
    n_neighbors: int = 15,
    min_dist: float = 0.3,
    resolution: float = 1.0,
    scale: bool = True,
    log2: bool = False,
    feature_mz=None,
    feature_table: str | Path | None = None,
    feature_tol: float = 0.01,
    feature_save: str | Path | None = None,
    random_state: int = 0,
    point_size: float = 8,
    title: str | None = None,
    save: str | Path | None = None,
    show: bool = False,
    dpi: int = 300,
):
    """PCA, Louvain, and UMAP from a normalized cell x metabolite matrix.

    ``norm`` selects the saved normalization. Clustering and UMAP both use the
    PCA scores. The figure colors the same embedding by file, by the groups in
    ``group_map`` when it is set, and by cluster. Files that share a group name
    are one color. ``feature_mz`` draws each matched metabolite on that same
    embedding, colored by log2 of its normalized intensity. Alternatively,
    feature_table selects detected features from a lipid assignment CSV.
    Table-based panels are saved in pages of up to 15 lipids.
    """
    if group_map:
        files = list(dict.fromkeys(group_map))
        per_file = load_selected_per_file_norm(output_dir, files, norm=norm)
    else:
        from scMAP.plot.io import load_per_file_norm_dir

        per_file = load_per_file_norm_dir(output_dir, norm=norm)
        files = list(per_file)
    matrix = load_merged_norm(per_file=per_file)
    if matrix.shape[0] < 3 or matrix.shape[1] < 2:
        raise ValueError(f"Need at least 3 cells and 2 metabolites, got {matrix.shape}.")

    matched = []
    names = None
    if feature_table is not None:
        if feature_mz is not None:
            raise ValueError("Choose either feature_table or feature_mz.")
        detected = matrix.columns[matrix.gt(0).any(axis=0)]
        if detected.empty:
            raise ValueError("No detected lipid peaks in the selected data.")
        matched, names = match_lipid_table(detected, feature_table, feature_tol)
        print(f"{Path(feature_table).stem}: {len(matched)} detected features matched")
    elif feature_mz is not None:
        matched, missing = _match_feature_mz(matrix.columns, feature_mz, feature_tol)
        print(f"feature m/z matched {len(matched)}/{len(feature_mz)}")
        if missing:
            print(f"Unmatched m/z: {missing}")

    prepared = _prepare_matrix(matrix, log2=log2, scale=scale)
    pcs = _pca_frame(prepared, n_pcs, random_state)
    graph = build_knn_graph(pcs, n_neighbors=n_neighbors, random_state=random_state)
    labels = louvain_clusters(graph, resolution=resolution, random_state=random_state)
    clusters = pd.Series(labels.astype(str), index=pcs.index, name="cluster")
    embedding = run_umap(
        pcs,
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
    )
    file_labels = pd.Series(matrix.index.get_level_values("File"), index=matrix.index, name="file")
    file_labels = file_labels.loc[embedding.index]
    group_labels = None
    group_order: list[str] = []
    if group_map:
        unknown = sorted(set(file_labels.astype(str)) - set(group_map))
        if unknown:
            raise ValueError(f"Files missing from group_map: {unknown}.")
        group_labels = file_labels.astype(str).map(group_map).rename("group")
        group_order = list(dict.fromkeys(group_map.values()))

    counts = clusters.value_counts().sort_index(key=lambda idx: idx.astype(int))
    count_text = ", ".join(f"{cid}={int(n)}" for cid, n in counts.items())
    print(
        f"norm={norm}  log2={log2}  scale={scale}  "
        f"cells={matrix.shape[0]}  metabolites={matrix.shape[1]}  "
        f"files={len(files)}"
    )
    print(f"clusters ({counts.size}): {count_text}")
    if group_labels is not None:
        group_counts = group_labels.value_counts().reindex(group_order)
        group_text = ", ".join(f"{name}={int(n)}" for name, n in group_counts.items())
        print(f"groups ({len(group_order)}): {group_text}")

    n_panels = 3 if group_labels is not None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6.3 * n_panels, 5.2))
    _scatter_labels(axes[0], embedding, file_labels, "File", point_size)
    if group_labels is not None:
        _scatter_labels(axes[1], embedding, group_labels, "Group", point_size, group_order)
        _scatter_labels(axes[2], embedding, clusters, "Cluster", point_size)
    else:
        _scatter_labels(axes[1], embedding, clusters, "Cluster", point_size)
    fig.suptitle(title or f"UMAP ({norm})", fontsize=13)
    fig.tight_layout()
    if save is not None:
        save = Path(save)
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
        print(f"saved: {save}")
    if show:
        plt.show()
    plt.close(fig)

    if matched:
        page_size = 15 if names is not None else len(matched)
        for start in range(0, len(matched), page_size):
            page_save = feature_save
            if feature_save is not None and len(matched) > page_size:
                path = Path(feature_save)
                page = start // page_size + 1
                page_save = path.with_name(f"{path.stem}_{page:02d}{path.suffix}")
            _scatter_features(
                embedding, matrix, matched[start:start + page_size],
                norm=norm, point_size=point_size, save=page_save, show=show,
                dpi=dpi, feature_names=names,
            )
    return None if show else fig


def plot_group_cluster_bars(
    output_dir: str | Path,
    *,
    norm: str,
    group_map: dict[str, str],
    n_pcs: int = 20,
    n_neighbors: int = 15,
    resolution: float = 1.0,
    scale: bool = True,
    log2: bool = False,
    random_state: int = 0,
    save: str | Path | None = None,
    show: bool = False,
    dpi: int = 300,
):
    """Stacked bars: within each merged group, the share of cells in each cluster.

    Clustering matches ``plot_norm_umap`` for the same normalization and
    parameters. UMAP is not recomputed; labels come from the same PCA and Louvain.
    """
    if not group_map:
        raise ValueError("group_map is required.")

    files = list(dict.fromkeys(group_map))
    per_file = load_selected_per_file_norm(output_dir, files, norm=norm)
    matrix = load_merged_norm(per_file=per_file)
    prepared = _prepare_matrix(matrix, log2=log2, scale=scale)
    pcs = _pca_frame(prepared, n_pcs, random_state)
    graph = build_knn_graph(pcs, n_neighbors=n_neighbors, random_state=random_state)
    labels = louvain_clusters(graph, resolution=resolution, random_state=random_state)
    clusters = pd.Series(labels.astype(str), index=pcs.index, name="cluster")
    file_labels = pd.Series(matrix.index.get_level_values("File"), index=matrix.index, name="file")
    file_labels = file_labels.loc[clusters.index]
    unknown = sorted(set(file_labels.astype(str)) - set(group_map))
    if unknown:
        raise ValueError(f"Files missing from group_map: {unknown}.")
    groups = file_labels.astype(str).map(group_map)
    group_order = list(dict.fromkeys(group_map.values()))
    cluster_order = [str(cid) for cid in sorted(clusters.astype(int).unique())]

    counts = pd.crosstab(groups, clusters).reindex(index=group_order, columns=cluster_order, fill_value=0)
    proportions = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    shown = (proportions * 100).round(1)
    shown.index.name = "group"
    print(shown.to_string())

    color_order = list(dict.fromkeys(clusters.astype(str)))
    cmap = plt.get_cmap("tab10" if len(color_order) <= 10 else "tab20")
    colors = {label: cmap(i % cmap.N) for i, label in enumerate(color_order)}

    fig, ax = plt.subplots(figsize=(max(4.8, 1.4 * len(group_order) + 2.2), 4.8))
    bottom = np.zeros(len(group_order), dtype=float)
    x = np.arange(len(group_order))
    for cluster_id in cluster_order:
        height = proportions[cluster_id].to_numpy(dtype=float)
        ax.bar(x, height, bottom=bottom, width=0.62, color=colors[cluster_id], label=cluster_id)
        for i, value in enumerate(height):
            if value >= 0.05:
                ax.text(x[i], bottom[i] + value / 2, f"{100 * value:.0f}%", ha="center", va="center", fontsize=8, color="white")
        bottom += height
    ax.set_xticks(x)
    ax.set_xticklabels(group_order)
    ax.set_ylabel("Proportion")
    ax.set_ylim(0, 1)
    ax.set_title("Cluster proportion in each merged group")
    ax.legend(title="Cluster", frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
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
