"""Notebook steps: same calls, filenames, and prints as scMAP_group_marker.ipynb."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd

from .cluster import (
    cluster_within_groups,
    embed_subset_umap,
    list_clusters,
    normalize_focus_sets,
    plot_feature_umaps,
    plot_subset_umap,
)
from .data import AnalysisData
from .heatmap import plot_marker_cluster_heatmap
from .markers import find_group_markers
from .subtype import (
    label_umap_polygon,
    plot_subtype_pool_bars,
    plot_subtype_umap,
    plot_subtype_umap_density,
    plot_subtype_umap_panels,
    plot_umap_polygon,
    split_cluster_by_feature,
)

__all__ = [
    "run_group_markers",
    "cluster_and_plot_umaps",
    "plot_group_heatmaps",
    "plot_feature_focus_umaps",
    "label_and_plot_lasso",
    "split_and_plot_subtype",
]


def run_group_markers(
    data: AnalysisData,
    groups: Sequence[str],
    plot_dir: str | Path,
    norm: str,
    *,
    n_markers: int = 5,
    test: str = "wilcoxon",
    min_pct: float = 0.2,
    logfc_threshold: float = 0.3,
    only_pos: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Each file vs the rest inside ``groups``, then write the marker tables."""
    marker_table, marker_top, marker_list = find_group_markers(
        data,
        groups=groups,
        n_markers=n_markers,
        test=test,
        min_pct=min_pct,
        logfc_threshold=logfc_threshold,
        only_pos=only_pos,
    )
    out = Path(plot_dir)
    tag = "_vs_".join(groups)
    marker_table.to_csv(out / f"markers_{tag}_{norm}.csv", index=False)
    marker_top.to_csv(out / f"markers_top{n_markers}_{tag}_{norm}.csv", index=False)
    print("n markers (union):", len(marker_list))
    print(marker_list)
    return marker_table, marker_top, marker_list


def cluster_and_plot_umaps(
    data: AnalysisData,
    groups: Sequence[str],
    plot_dir: str | Path,
    norm: str,
    *,
    focus=None,
    n_pcs: int = 30,
    n_neighbors: int = 50,
    prune_snn: float = 0.02,
    resolution: float = 0.05,
    min_cluster_size: int = 2,
    umap_n_neighbors: int = 10,
    umap_min_dist: float = 0.03,
    point_size: float = 30,
) -> tuple[pd.Series, pd.DataFrame]:
    """Cluster ``groups``, embed one UMAP, then plot all-files and each focus set."""
    clustered = cluster_within_groups(
        data,
        groups=groups,
        n_pcs=n_pcs,
        n_neighbors=n_neighbors,
        prune_snn=prune_snn,
        resolution=resolution,
        min_cluster_size=min_cluster_size,
    )
    cluster_labels = clustered.labels
    print("clusters in selected groups:", list_clusters(cluster_labels))
    print(cluster_labels.value_counts().sort_index())

    umap_coords = embed_subset_umap(
        clustered.pca,
        n_neighbors=umap_n_neighbors,
        min_dist=umap_min_dist,
    )
    out = Path(plot_dir)
    tag = "_".join(groups)
    plot_subset_umap(
        umap_coords,
        cluster_labels,
        color_by="cluster",
        point_size=point_size,
        title="UMAP by cluster",
        save=out / f"umap_{tag}_{norm}_by_cluster.svg",
    )
    plot_subset_umap(
        umap_coords,
        cluster_labels,
        color_by="file",
        point_size=point_size,
        title="UMAP by file",
        save=out / f"umap_{tag}_{norm}_by_file.svg",
    )
    for focus_tag, focus_files in normalize_focus_sets(focus):
        plot_subset_umap(
            umap_coords,
            cluster_labels,
            color_by="cluster",
            keep_files=focus_files,
            point_size=point_size,
            title=f"UMAP by cluster (focus {focus_tag})",
            save=out / f"umap_{tag}_focus_{focus_tag}_{norm}_by_cluster.svg",
        )
        plot_subset_umap(
            umap_coords,
            cluster_labels,
            color_by="file",
            keep_files=focus_files,
            point_size=point_size,
            title=f"UMAP by file (focus {focus_tag})",
            save=out / f"umap_{tag}_focus_{focus_tag}_{norm}_by_file.svg",
        )
    return cluster_labels, umap_coords


def plot_group_heatmaps(
    data: AnalysisData,
    groups: Sequence[str],
    features: Sequence,
    cluster_labels: pd.Series,
    clusters: Sequence[str],
    marker_top: pd.DataFrame,
    plot_dir: str | Path,
    norm: str,
    *,
    focus=None,
    aggregate: str = "mean",
    log2: bool = True,
    zscore: bool = True,
):
    """Marker x cluster heatmap for ``groups``, then one heatmap per focus set."""
    out = Path(plot_dir)
    cluster_tag = "-".join(clusters)
    plot_marker_cluster_heatmap(
        data,
        groups=groups,
        features=features,
        cluster_labels=cluster_labels,
        clusters=clusters,
        marker_top=marker_top,
        aggregate=aggregate,
        log2=log2,
        zscore=zscore,
        save=out / f"heatmap_{'_'.join(groups)}_c{cluster_tag}_{norm}.svg",
    )
    for focus_tag, focus_files in normalize_focus_sets(focus):
        plot_marker_cluster_heatmap(
            data,
            groups=focus_files,
            features=features,
            cluster_labels=cluster_labels,
            clusters=clusters,
            marker_top=marker_top,
            aggregate=aggregate,
            log2=log2,
            zscore=zscore,
            save=out / f"heatmap_focus_{focus_tag}_c{cluster_tag}_{norm}.svg",
        )


def plot_feature_focus_umaps(
    data: AnalysisData,
    umap_coords: pd.DataFrame,
    features: Sequence,
    plot_dir: str | Path,
    *,
    focus=None,
    log_color: bool = True,
    point_size: float = 30,
) -> None:
    """Feature UMAPs on existing coordinates, plus one gray-background set per focus."""
    plot_feature_umaps(
        data,
        umap_coords,
        features,
        plot_dir,
        log_color=log_color,
        point_size=point_size,
    )
    for focus_tag, focus_files in normalize_focus_sets(focus):
        plot_feature_umaps(
            data,
            umap_coords,
            features,
            plot_dir,
            keep_files=focus_files,
            log_color=log_color,
            point_size=point_size,
            prefix=f"umap_feature_focus_{focus_tag}",
        )


def label_and_plot_lasso(
    umap_coords: pd.DataFrame,
    vertices,
    cluster_labels: pd.Series,
    plot_dir: str | Path,
    norm: str,
    *,
    clusters: Sequence[str] | None = None,
    pool_map: dict[str, Sequence[str]] | None = None,
    focus=None,
    point_size: float = 30,
) -> pd.Series:
    """Label cells inside the lasso and draw the polygon on the full and focus UMAPs."""
    region_labels = label_umap_polygon(
        umap_coords,
        vertices,
        cluster_labels=cluster_labels,
        clusters=clusters,
        pool_map=pool_map,
    )
    out = Path(plot_dir)
    plot_umap_polygon(
        umap_coords,
        vertices,
        cluster_labels,
        clusters=clusters,
        point_size=point_size,
        title="UMAP lasso",
        save=out / f"umap_lasso_{norm}.svg",
    )
    for focus_tag, focus_files in normalize_focus_sets(focus):
        plot_umap_polygon(
            umap_coords,
            vertices,
            cluster_labels,
            clusters=clusters,
            keep_files=focus_files,
            point_size=point_size,
            title=f"UMAP lasso (focus {focus_tag})",
            save=out / f"umap_lasso_focus_{focus_tag}_{norm}.svg",
        )
    return region_labels


def split_and_plot_subtype(
    data: AnalysisData,
    region_labels: pd.Series,
    umap_coords: pd.DataFrame,
    vertices,
    feature,
    pool_map: dict[str, Sequence[str]],
    allowed_files: Sequence[str],
    plot_dir: str | Path,
    norm: str,
    *,
    cluster: str = "lasso",
    cutoff_rule: str | float | None = "quartile",
    focus=None,
    point_size: float = 30,
):
    """Split the lasso by one m/z, save the pool table, and plot bars plus UMAPs."""
    subtype = split_cluster_by_feature(
        data,
        region_labels,
        cluster=cluster,
        feature=feature,
        pool_map=pool_map,
        allowed_files=allowed_files,
        cutoff_rule=cutoff_rule,
    )
    feat_tag = str(subtype.feature).replace(".", "p")
    out = Path(plot_dir)
    subtype.summary.to_csv(out / f"subtype_lasso_{feat_tag}_{norm}.csv", index=False)
    plot_subtype_pool_bars(
        subtype,
        save=out / f"subtype_lasso_{feat_tag}_{norm}.svg",
    )
    plot_subtype_umap(
        umap_coords,
        subtype,
        polygon=vertices,
        point_size=point_size,
        title=f"UMAP lasso by {subtype.feature}",
        save=out / f"umap_subtype_lasso_{feat_tag}_{norm}.svg",
    )
    plot_subtype_umap_panels(
        umap_coords,
        subtype,
        polygon=vertices,
        point_size=point_size,
        title=f"UMAP lasso by {subtype.feature}",
        save=out / f"umap_subtype_lasso_{feat_tag}_{norm}_panels.svg",
    )
    plot_subtype_umap_density(
        umap_coords,
        subtype,
        polygon=vertices,
        point_size=point_size,
        title=f"UMAP lasso density by {subtype.feature}",
        save=out / f"umap_subtype_lasso_{feat_tag}_{norm}_density.svg",
    )
    for focus_tag, focus_files in normalize_focus_sets(focus):
        plot_subtype_umap(
            umap_coords,
            subtype,
            keep_files=focus_files,
            polygon=vertices,
            point_size=point_size,
            title=f"UMAP lasso by {subtype.feature} (focus {focus_tag})",
            save=out / f"umap_subtype_lasso_{feat_tag}_focus_{focus_tag}_{norm}.svg",
        )
        plot_subtype_umap_panels(
            umap_coords,
            subtype,
            keep_files=focus_files,
            polygon=vertices,
            point_size=point_size,
            title=f"UMAP lasso by {subtype.feature} (focus {focus_tag})",
            save=out / f"umap_subtype_lasso_{feat_tag}_focus_{focus_tag}_{norm}_panels.svg",
        )
        plot_subtype_umap_density(
            umap_coords,
            subtype,
            keep_files=focus_files,
            polygon=vertices,
            point_size=point_size,
            title=f"UMAP lasso density by {subtype.feature} (focus {focus_tag})",
            save=out / f"umap_subtype_lasso_{feat_tag}_focus_{focus_tag}_{norm}_density.svg",
        )
    return subtype
