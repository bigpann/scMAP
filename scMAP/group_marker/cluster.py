"""Cluster cells inside a selected group range (scale + PCA + SNN Louvain)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from scMAP.method.graph_cluster import build_knn_graph, louvain_clusters
from scMAP.method.pca import run_pca
from scMAP.method.pipeline_utils import resolve_mz_column
from scMAP.method.plot import save_embedding_plot, save_umap_feature_plot
from scMAP.method.scale import scale_matrix
from scMAP.method.umap_reducer import run_umap

from .data import AnalysisData

__all__ = [
    "SubsetClusters",
    "cluster_within_groups",
    "embed_subset_umap",
    "list_clusters",
    "filter_by_files",
    "normalize_focus_sets",
    "plot_subset_umap",
    "plot_feature_umaps",
]


def _cluster_sort_key(cid: str) -> tuple:
    try:
        return (0, int(cid))
    except (TypeError, ValueError):
        return (1, str(cid))


def list_clusters(cluster_labels: pd.Series) -> list[str]:
    vals = cluster_labels.dropna().astype(str)
    vals = vals[~vals.isin({"nan", "None", ""})]
    return sorted(vals.unique().tolist(), key=_cluster_sort_key)


@dataclass
class SubsetClusters:
    """Clustering on a file subset: labels plus the PCA used to make them."""

    labels: pd.Series
    pca: pd.DataFrame


def cluster_within_groups(
    data: AnalysisData,
    groups: Sequence[str],
    *,
    n_pcs: int = 30,
    n_neighbors: int = 50,
    prune_snn: float = 0.02,
    resolution: float = 0.3,
    random_state: int = 0,
    clip_value: float = 10.0,
    min_cluster_size: int = 2,
) -> SubsetClusters:
    """Run clustering on cells from ``groups`` only.

    Clusters smaller than ``min_cluster_size`` are merged into the cluster
    they connect to most strongly on the SNN graph. Resolution is unchanged,
    so large clusters stay separate.
    """
    expr, _, _ = data.subset(groups)
    n_cells, n_features = expr.shape
    if n_cells < 2:
        raise ValueError(f"Need at least 2 cells in groups {list(groups)}; got {n_cells}.")
    if n_features < 2:
        raise ValueError(f"Need at least 2 features to cluster; got {n_features}.")

    scaled = scale_matrix(expr, center=True, scale=True, clip_value=float(clip_value))
    n_pcs_use = min(int(n_pcs), n_cells - 1, n_features)
    if n_pcs_use < 2:
        raise ValueError(
            f"Not enough dimensions for PCA (cells={n_cells}, features={n_features})."
        )
    pca = run_pca(scaled, n_components=n_pcs_use, center=False, scale=False)
    embeddings = pca["cell_embeddings"]
    graph = build_knn_graph(
        embeddings,
        n_neighbors=int(n_neighbors),
        metric="euclidean",
        random_state=int(random_state),
        graph_method="snn",
        prune_snn=float(prune_snn),
        sparse_adjacency=True,
    )
    labels = louvain_clusters(
        neighbor_graph=graph,
        resolution=float(resolution),
        random_state=int(random_state),
    )
    if len(labels) != n_cells:
        raise ValueError(
            f"Cluster label length mismatch: got {len(labels)}, expected {n_cells}."
        )
    labels = _merge_small_clusters(labels, graph, min_cluster_size)
    return SubsetClusters(
        labels=pd.Series(labels, index=expr.index, name="cluster").astype(str),
        pca=embeddings,
    )


def _merge_small_clusters(labels: np.ndarray, graph, min_cluster_size: int) -> np.ndarray:
    """Move cells in clusters smaller than ``min_cluster_size`` onto a neighbor cluster."""
    labels = np.asarray(labels, dtype=int).copy()
    min_size = int(min_cluster_size)
    if min_size <= 1:
        return labels
    adjacency = graph.adjacency
    knn_indices = np.asarray(graph.knn_indices)
    knn_distances = np.asarray(graph.knn_distances)
    before = sorted({str(int(c)) for c in labels}, key=_cluster_sort_key)
    for _ in range(len(labels)):
        ids, counts = np.unique(labels, return_counts=True)
        small = [(int(cid), int(count)) for cid, count in zip(ids, counts) if int(count) < min_size]
        if not small:
            break
        cid = min(small, key=lambda item: (item[1], item[0]))[0]
        members = np.flatnonzero(labels == cid)
        weights: dict[int, float] = {}
        for i in members:
            neighbors = adjacency.getrow(int(i))
            for j, weight in zip(neighbors.indices, neighbors.data, strict=True):
                other = int(labels[int(j)])
                if other == cid:
                    continue
                weights[other] = weights.get(other, 0.0) + float(weight)
        if weights:
            target = max(
                weights,
                key=lambda other: (weights[other], int((labels == other).sum()), -other),
            )
            labels[members] = target
            continue
        best: tuple[float, int, int] | None = None
        for i in members:
            for dist, j in zip(knn_distances[int(i)], knn_indices[int(i)]):
                if j < 0:
                    continue
                other = int(labels[int(j)])
                if other == cid:
                    continue
                cand = (float(dist), -int((labels == other).sum()), other)
                if best is None or cand < best:
                    best = cand
        if best is None:
            break
        labels[members] = best[2]
    after = {str(int(c)) for c in labels}
    removed = [cid for cid in before if cid not in after]
    if removed:
        print(
            f"Merged {len(removed)} cluster(s) smaller than {min_size} "
            f"into their strongest SNN neighbor: {removed}"
        )
    return labels


def embed_subset_umap(
    pca: pd.DataFrame,
    *,
    n_neighbors: int = 10,
    min_dist: float = 0.03,
    random_state: int = 0,
) -> pd.DataFrame:
    """UMAP on the subset PCA (same cells/reduction as ``cluster_within_groups``)."""
    return run_umap(
        pca,
        n_components=2,
        n_neighbors=int(n_neighbors),
        min_dist=float(min_dist),
        random_state=int(random_state),
    )


def filter_by_files(frame: pd.DataFrame | pd.Series, files: Sequence[str]):
    """Keep rows whose MultiIndex ``File`` level is in ``files`` (no re-embedding)."""
    wanted = [str(f) for f in files]
    if not wanted:
        raise ValueError("files must be a non-empty list of file names.")
    index = frame.index
    if not isinstance(index, pd.MultiIndex) or "File" not in list(index.names):
        raise ValueError("Expected a MultiIndex including 'File' to filter points.")
    present = set(index.get_level_values("File").astype(str))
    missing = [f for f in wanted if f not in present]
    if missing:
        raise ValueError(
            f"File(s) not in this embedding: {missing}. Available: {sorted(present)}"
        )
    mask = index.get_level_values("File").astype(str).isin(wanted)
    out = frame.loc[mask]
    if len(out) == 0:
        raise ValueError(f"No cells left after keeping files {wanted}.")
    return out


def _focus_tag(name: str) -> str:
    text = str(name).strip() or "focus"
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text)


def normalize_focus_sets(focus) -> list[tuple[str, list[str]]]:
    """Normalize ``heatmap_focus`` to ``[(tag, files), ...]``.

    Accepted forms:
    - ``None`` / ``[]``: no extra focus plots
    - ``["DAY13-1", "DAY13-2"]``: one focus (current notebook style)
    - ``[["DAY13-1", ...], ["DAY0-2", ...]]``: several focuses
    - ``{"DAY13": ["DAY13-1", ...], "DAY0": [...]}``: several named focuses
    """
    if focus is None:
        return []
    if isinstance(focus, dict):
        out: list[tuple[str, list[str]]] = []
        for name, files in focus.items():
            file_list = [str(f) for f in files]
            if not file_list:
                raise ValueError(f"heatmap_focus[{name!r}] is empty.")
            out.append((_focus_tag(name), file_list))
        return out
    if isinstance(focus, (str, bytes)):
        raise ValueError(
            "heatmap_focus must be a list of files, a list of file lists, "
            "or a dict of name -> files."
        )
    seq = list(focus)
    if not seq:
        return []
    if isinstance(seq[0], (str, bytes)):
        files = [str(f) for f in seq]
        return [(_focus_tag("_".join(files)), files)]
    out = []
    for i, item in enumerate(seq):
        if isinstance(item, (str, bytes)):
            raise ValueError(
                "Do not mix file names and file lists in heatmap_focus. "
                "Use a flat list (one focus) or a list of lists / dict (multiple)."
            )
        files = [str(f) for f in item]
        if not files:
            raise ValueError(f"heatmap_focus[{i}] is empty.")
        out.append((_focus_tag("_".join(files)), files))
    return out


def plot_subset_umap(
    umap_coords: pd.DataFrame,
    cluster_labels: pd.Series,
    *,
    color_by: str = "cluster",
    keep_files: Sequence[str] | None = None,
    save: str | Path | None = None,
    point_size: float = 10.0,
    title: str | None = None,
    show: bool = True,
) -> None:
    """Color subset UMAP by local cluster labels or by file.

    ``keep_files`` highlights those files on the existing UMAP (no new reduction).
    Other cells stay in place and are drawn gray. Cluster/file colors are
    assigned from the unfiltered labels so the same id keeps the same color.
    """
    key = str(color_by).strip().lower()
    if key not in {"cluster", "file"}:
        raise ValueError("color_by must be 'cluster' or 'file'.")
    if key == "cluster":
        color_order = list_clusters(cluster_labels)
    else:
        color_order = sorted(
            cluster_labels.index.get_level_values("File").astype(str).unique().tolist()
        )
    aligned = cluster_labels.reindex(umap_coords.index)
    if aligned.isna().any():
        raise ValueError("cluster_labels missing for some UMAP cells.")
    files = pd.Series(
        aligned.index.get_level_values("File").astype(str),
        index=aligned.index,
    )
    cluster_vals = aligned.astype(str)
    if keep_files is not None:
        filter_by_files(umap_coords, keep_files)
        in_focus = files.isin([str(f) for f in keep_files])
        cluster_vals = cluster_vals.where(in_focus)
        files = files.where(in_focus)
    metadata = pd.DataFrame(
        {
            "cluster": cluster_vals.to_numpy(),
            "file": files.to_numpy(),
        },
        index=umap_coords.index,
    )
    save_embedding_plot(
        umap_coords,
        metadata=metadata,
        color_by=key,
        path=save,
        figsize=(8, 8),
        point_size=float(point_size),
        alpha=0.7,
        title=title or f"UMAP by {key}",
        xlabel="UMAP_1",
        ylabel="UMAP_2",
        color_order=color_order,
        show=show,
    )


def _match_expr_columns(columns, features: Sequence) -> tuple[list, list]:
    cols, skipped = [], []
    for feat in features:
        try:
            col = resolve_mz_column(columns, float(feat))
        except (TypeError, ValueError):
            if feat in columns:
                col = feat
            else:
                skipped.append(feat)
                continue
        if col not in cols:
            cols.append(col)
    return cols, skipped


def _feature_filename(col) -> str:
    text = str(col).replace(".", "p")
    return "".join(ch if ch.isalnum() or ch in {"p", "_", "-"} else "_" for ch in text)


def plot_feature_umaps(
    data: AnalysisData,
    umap_coords: pd.DataFrame,
    features: Sequence,
    save_dir: str | Path,
    *,
    keep_files: Sequence[str] | None = None,
    log_color: bool = True,
    cmap: str = "viridis",
    point_size: float = 8.0,
    prefix: str = "umap_feature",
    show: bool = True,
) -> list[Path]:
    """FeaturePlot-style UMAPs colored by metabolite intensity in the same UMAP space.

    Coordinates are taken from ``umap_coords`` (no re-embedding). Missing m/z
    values are skipped. If ``keep_files`` is set, those cells keep the intensity
    colormap and the rest are drawn gray in the same coordinates.
    """
    if umap_coords.empty or umap_coords.shape[1] < 2:
        raise ValueError("umap_coords must be a non-empty DataFrame with at least 2 columns.")
    if not features:
        raise ValueError("features is empty.")

    cols, skipped = _match_expr_columns(data.expr.columns, features)
    if skipped:
        print(f"Skipping {len(skipped)} feature(s) not in the matrix: {skipped}")
    if not cols:
        raise ValueError("None of the requested features are in the expression matrix.")

    highlight = None
    if keep_files is not None:
        filter_by_files(umap_coords, keep_files)
        wanted = {str(f) for f in keep_files}
        highlight = pd.Series(
            umap_coords.index.get_level_values("File").astype(str).isin(wanted),
            index=umap_coords.index,
        )

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for col in cols:
        values = data.expr[col].reindex(umap_coords.index)
        path = out_dir / f"{prefix}_{_feature_filename(col)}.svg"
        save_umap_feature_plot(
            umap_coords,
            values,
            path=path,
            figsize=(8, 8),
            point_size=float(point_size),
            alpha=0.8,
            cmap=cmap,
            title=f"UMAP  {col}" if prefix == "umap_feature" else f"UMAP  {col}  ({prefix})",
            xlabel="UMAP_1",
            ylabel="UMAP_2",
            log_color=log_color,
            highlight=highlight,
            show=show,
        )
        saved.append(path)
        print(f"saved {path}")
    return saved
