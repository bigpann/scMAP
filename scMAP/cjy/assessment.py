"""Descriptive assessment of the three per-file scMAP_test exports."""
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from scMAP.method.graph_cluster import build_knn_graph, louvain_clusters
from scMAP.method.pca import run_pca
from scMAP.method.scale import scale_matrix
from scMAP.method.umap_reducer import run_umap
from scMAP.plot.io import load_selected_per_file_norm
from .figures import plot_assessment


GROUPS = ("P51D3", "P56D4", "P59D4")


def _load(output, norm):
    frames = load_selected_per_file_norm(output, GROUPS, norm=norm)
    columns = frames[GROUPS[0]].columns
    for name, frame in frames.items():
        if frame.empty or not frame.index.is_unique or frame.index.hasnans:
            raise ValueError(f"{name}: empty matrix or invalid cell identifiers")
        if not columns.is_unique or set(frame.columns) != set(columns):
            raise ValueError(f"{name}: m/z columns differ between exports")
        values = frame.to_numpy(dtype=float)
        if np.isinf(values).any() or (values < 0).any():
            raise ValueError(f"{name}: expected nonnegative normalized intensities")
    return pd.concat(frames, names=["group", "cell"]).astype(float)


def _quality(matrix):
    positive = matrix.gt(0)
    qc = pd.DataFrame(index=matrix.index)
    qc["detected"] = positive.sum(axis=1)
    qc["missing"] = matrix.isna().sum(axis=1)
    qc["dominant_fraction"] = matrix.max(axis=1) / matrix.sum(axis=1).replace(0, np.nan)
    qc["included"] = qc.detected.gt(0)
    summary = qc.groupby(level="group").agg(
        cells=("included", "size"), included=("included", "sum"),
        median_detected=("detected", "median"), median_missing=("missing", "median"),
        median_dominant_fraction=("dominant_fraction", "median"),
    )
    return qc, summary


def _assignments(reference, columns):
    ref = pd.read_csv(reference)
    lookup = ref.groupby("Theoretical mass, m/z")["Metabolites assignment"].agg(
        lambda values: " / ".join(dict.fromkeys(values.dropna().astype(str)))
    )
    return lookup.reindex(columns).fillna("").rename("candidate_assignment")


def _markers(matrix, labels, names):
    """Compare every pair with ties worth half a win, then weight opponents equally."""
    subsets = {label: matrix.loc[labels.eq(label)] for label in sorted(labels.unique())}
    columns = ["label", "mz", "candidate_assignment", "cells", "detection", "median",
               "mean", "mean_auc", "min_auc", "max_auc", "direction", "strength", "candidate"]
    if len(subsets) < 2:
        return pd.DataFrame(columns=columns)
    comparisons = {label: [] for label in subsets}
    for a, b in combinations(subsets, 2):
        left, right = subsets[a], subsets[b]
        n, m = len(left), len(right)
        ranks = rankdata(pd.concat([left, right]).to_numpy(), axis=0)
        auc = (ranks[:n].sum(axis=0) - n * (n + 1) / 2) / (n * m)
        comparisons[a].append(auc)
        comparisons[b].append(1 - auc)
    pieces = []
    for label, sub in subsets.items():
        table = pd.DataFrame(dict(label=label, candidate_assignment=names, cells=len(sub),
                                  detection=sub.gt(0).mean(), median=sub.median(), mean=sub.mean()))
        table["mean_auc"] = np.mean(comparisons[label], axis=0)
        table["min_auc"] = np.min(comparisons[label], axis=0)
        table["max_auc"] = np.max(comparisons[label], axis=0)
        other_detection = pd.concat(
            [v.gt(0).mean() for k, v in subsets.items() if k != label], axis=1
        ).min(axis=1)
        higher = (table.min_auc > 0.5) & (table.detection >= 0.2)
        lower = (table.max_auc < 0.5) & (other_detection >= 0.2)
        table["candidate"] = higher | lower
        table["direction"] = np.select([higher, lower], ["higher", "lower"], default="")
        table["strength"] = (table.mean_auc - 0.5).abs()
        pieces.append(table.rename_axis("mz").reset_index())
    return pd.concat(pieces)[columns].sort_values(
        ["label", "candidate", "strength", "mz"],
        ascending=[True, False, False, True], ignore_index=True)


def run_assessment(output, reference, norm="gmean", resolution=0.6, seed=7, show=True):
    """Write per-cell QC, exploratory partitions, rankings and figures. Return group QC."""
    output = Path(output)
    raw = _load(output, norm)
    qc, summary = _quality(raw)
    folder = output / "assessment" / norm
    folder.mkdir(parents=True, exist_ok=True)
    qc.to_csv(folder / "cell_qc.csv")
    summary.to_csv(folder / "group_qc.csv")
    if summary.included.min() == 0:
        raise ValueError("A group has no cells with positive intensity. Inspect group_qc.csv.")

    matrix = raw.loc[qc.included].fillna(0)
    # A single-lipid geometric mean can yield 1 +/- a few ulps for that lipid.
    # Tie numerically constant columns before both PCA scaling and AUC ranking.
    near_constant = np.isclose(matrix.min(), matrix.max(), rtol=1e-12, atol=0)
    for mz in matrix.columns[near_constant]:
        matrix[mz] = matrix[mz].median()
    groups = matrix.index.get_level_values("group").to_series(index=matrix.index)
    # An informative feature may be confined to the smallest organoid sample.
    prevalence = matrix.gt(0).groupby(groups).mean().max()
    features = matrix.columns[(prevalence >= 0.1) & (matrix.max() > matrix.min())]
    if len(features) < 2 or len(matrix) < 4:
        raise ValueError("PCA/UMAP require at least two variable features and four usable cells.")
    scaled = scale_matrix(np.sqrt(matrix[features]), clip_value=10)
    pca = run_pca(scaled, n_components=min(20, len(features), len(matrix)-1))
    pcs = pca["cell_embeddings"]
    neighbors = min(20, len(matrix)-1)
    graph = build_knn_graph(pcs, n_neighbors=neighbors, graph_method="snn",
                            sparse_adjacency=True, random_state=seed)
    ids = louvain_clusters(graph, resolution=resolution, random_state=seed)
    clusters = pd.Series([f"C{i+1}" for i in ids], index=matrix.index, name="cluster")
    umap = run_umap(pcs, n_neighbors=neighbors, min_dist=0.3, random_state=seed)
    cells = pd.concat([pcs, umap, clusters], axis=1)
    cells.to_csv(folder / "cell_embeddings.csv")
    pd.crosstab(groups, clusters).to_csv(folder / "group_cluster_counts.csv")
    names = _assignments(reference, matrix.columns)
    rankings = {}
    for key, labels in [("group", groups), ("cluster", clusters)]:
        eligible = labels.map(labels.value_counts()).ge(3) if key == "cluster" else qc.included.loc[matrix.index]
        rankings[key] = _markers(matrix.loc[eligible], labels.loc[eligible], names)
        rankings[key].to_csv(folder / f"{key}_features.csv", index=False)
    plot_assessment(qc, matrix, cells, groups, rankings, names, norm, folder, show,
                    pca["explained_variance_ratio"])
    return summary
