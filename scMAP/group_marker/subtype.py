"""Split one cluster into high/low subtypes by a single feature."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scMAP.method.pipeline_utils import resolve_mz_column
from scMAP.method.plot import save_embedding_plot

from .cluster import filter_by_files, list_clusters
from .data import AnalysisData

__all__ = [
    "ClusterSubtypeSplit",
    "label_umap_box",
    "label_umap_polygon",
    "plot_subtype_pool_bars",
    "plot_subtype_umap",
    "plot_subtype_umap_density",
    "plot_subtype_umap_panels",
    "plot_umap_box",
    "plot_umap_polygon",
    "cutoff_reference_table",
    "select_feature_cutoff",
    "split_cluster_by_feature",
    "umap_box_mask",
    "umap_polygon_mask",
]


@dataclass
class ClusterSubtypeSplit:
    """High/low labels for one cluster, plus pool proportions inside that cluster."""

    cluster: str
    feature: object
    low_label: str
    high_label: str
    cutoff: float
    cutoff_method: str
    labels: pd.Series
    summary: pd.DataFrame


def _file_to_pool(
    pool_map: dict[str, Sequence[str]],
    allowed_files: Sequence[str] | None,
) -> dict[str, str]:
    if not pool_map:
        raise ValueError("pool_map is empty.")
    file_to_pool: dict[str, str] = {}
    for pool_name, files in pool_map.items():
        if not files:
            raise ValueError(f"Pool {pool_name!r} has no files.")
        for fn in files:
            name = str(fn)
            if name in file_to_pool:
                raise ValueError(
                    f"File {name!r} is in both {file_to_pool[name]!r} and {pool_name!r}."
                )
            file_to_pool[name] = str(pool_name)
    if allowed_files is not None:
        allowed = {str(f) for f in allowed_files}
        extra = [f for f in file_to_pool if f not in allowed]
        if extra:
            raise ValueError(
                f"Pooled file(s) {extra} are not in allowed_files (heatmap_groups). "
                f"Allowed: {sorted(allowed)}"
            )
    return file_to_pool


def _resolve_feature(columns, feature):
    try:
        return resolve_mz_column(columns, float(feature))
    except (TypeError, ValueError):
        if feature in columns:
            return feature
        raise ValueError(f"Feature {feature!r} is not in the expression matrix.") from None


def _subtype_names(feature) -> tuple[str, str]:
    text = str(feature)
    return f"{text}_low", f"{text}_high"


def _axis_limits(pair, name: str) -> tuple[float, float]:
    try:
        a, b = float(pair[0]), float(pair[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"{name} must be a pair of finite numbers, got {pair!r}.") from exc
    if not np.isfinite(a) or not np.isfinite(b):
        raise ValueError(f"{name} limits must be finite, got {pair!r}.")
    if a == b:
        raise ValueError(f"{name} limits are equal ({a}).")
    return (min(a, b), max(a, b))


def umap_box_limits(x, y) -> tuple[float, float, float, float]:
    """Return ``(xmin, xmax, ymin, ymax)`` with each axis sorted."""
    xmin, xmax = _axis_limits(x, "x")
    ymin, ymax = _axis_limits(y, "y")
    return xmin, xmax, ymin, ymax


def umap_box_mask(umap_coords: pd.DataFrame, x, y) -> pd.Series:
    """Closed rectangle on the first two UMAP columns. Limits may be reversed."""
    if umap_coords.empty or umap_coords.shape[1] < 2:
        raise ValueError("umap_coords must be a non-empty DataFrame with at least 2 columns.")
    xmin, xmax, ymin, ymax = umap_box_limits(x, y)
    xy = umap_coords.iloc[:, :2].to_numpy(dtype=float)
    finite = np.isfinite(xy).all(axis=1)
    inside = (
        finite
        & (xy[:, 0] >= xmin)
        & (xy[:, 0] <= xmax)
        & (xy[:, 1] >= ymin)
        & (xy[:, 1] <= ymax)
    )
    return pd.Series(inside, index=umap_coords.index, name="in_box")


def closed_polygon(vertices) -> np.ndarray:
    """Return a finite closed (N, 2) ring. The first point is repeated at the end."""
    verts = np.asarray(vertices, dtype=float)
    if verts.ndim != 2 or verts.shape[1] != 2 or len(verts) < 3:
        raise ValueError("A lasso needs at least 3 (x, y) vertices.")
    if not np.isfinite(verts).all():
        raise ValueError("Lasso vertices must be finite.")
    if not np.allclose(verts[0], verts[-1]):
        verts = np.vstack([verts, verts[0]])
    return verts


def umap_polygon_mask(umap_coords: pd.DataFrame, vertices) -> pd.Series:
    """Cells whose UMAP coordinate lies inside the closed polygon."""
    if umap_coords.empty or umap_coords.shape[1] < 2:
        raise ValueError("umap_coords must be a non-empty DataFrame with at least 2 columns.")
    from matplotlib.path import Path as MplPath

    ring = closed_polygon(vertices)
    xy = umap_coords.iloc[:, :2].to_numpy(dtype=float)
    finite = np.isfinite(xy).all(axis=1)
    inside = np.zeros(len(xy), dtype=bool)
    if finite.any():
        inside[finite] = MplPath(ring).contains_points(xy[finite])
    return pd.Series(inside, index=umap_coords.index, name="in_polygon")


def _restrict_clusters(inside: pd.Series, umap_coords: pd.DataFrame, cluster_labels, clusters):
    if clusters is None:
        return inside
    if cluster_labels is None:
        raise ValueError("clusters requires cluster_labels.")
    wanted = {str(c) for c in clusters}
    if not wanted:
        raise ValueError("clusters is empty.")
    aligned = cluster_labels.reindex(umap_coords.index).astype(str)
    return inside & aligned.isin(list(wanted))


def _region_labels(
    umap_coords: pd.DataFrame,
    inside: pd.Series,
    *,
    label: str,
    cluster_labels: pd.Series | None,
    clusters: Sequence[str] | None,
    pool_map: dict[str, Sequence[str]] | None,
    header: str,
    empty_message: str,
) -> pd.Series:
    inside = _restrict_clusters(inside, umap_coords, cluster_labels, clusters)
    if not bool(inside.any()):
        raise ValueError(empty_message)
    out = pd.Series(pd.NA, index=umap_coords.index, dtype="object", name="region")
    out.loc[inside] = str(label)
    print(header)
    print(f"cells in {label}: {int(inside.sum())}")
    if cluster_labels is not None:
        names = cluster_labels.reindex(umap_coords.index).astype(str)
        names = names.loc[inside.to_numpy()]
        counts = names.value_counts()
        ordered = [c for c in list_clusters(names) if c in counts.index]
        print(f"Louvain labels inside the {label}:")
        louvain_counts = counts.reindex(ordered).astype(int)
        louvain_counts.index.name = None
        louvain_counts.name = None
        print(louvain_counts.to_string())
    if pool_map:
        files = pd.Series(
            umap_coords.index.get_level_values("File").astype(str),
            index=umap_coords.index,
        )
        file_to_pool: dict[str, str] = {}
        for pool_name, pool_files in pool_map.items():
            for fn in pool_files:
                file_to_pool[str(fn)] = str(pool_name)
        pooled = files.loc[inside.to_numpy()].map(file_to_pool).fillna("(not in pool_map)")
        pool_counts = pooled.value_counts()
        pool_counts.index.name = None
        pool_counts.name = None
        print(f"cells in {label} by pool:")
        print(pool_counts.to_string())
    return out


def label_umap_box(
    umap_coords: pd.DataFrame,
    x,
    y,
    *,
    label: str = "box",
    cluster_labels: pd.Series | None = None,
    clusters: Sequence[str] | None = None,
    pool_map: dict[str, Sequence[str]] | None = None,
) -> pd.Series:
    """Mark cells inside a UMAP rectangle.

    Every cell inside the box gets ``label``. Cells outside are missing.
    ``clusters`` keeps only those Louvain ids inside the box. The printed
    Louvain counts show which automatic ids the box actually contains.
    """
    xmin, xmax, ymin, ymax = umap_box_limits(x, y)
    inside = umap_box_mask(umap_coords, x, y)
    return _region_labels(
        umap_coords,
        inside,
        label=label,
        cluster_labels=cluster_labels,
        clusters=clusters,
        pool_map=pool_map,
        header=f"UMAP box x=({xmin:g}, {xmax:g}), y=({ymin:g}, {ymax:g})",
        empty_message=f"No cells inside x=({xmin:g}, {xmax:g}), y=({ymin:g}, {ymax:g}).",
    )


def label_umap_polygon(
    umap_coords: pd.DataFrame,
    vertices,
    *,
    label: str = "lasso",
    cluster_labels: pd.Series | None = None,
    clusters: Sequence[str] | None = None,
    pool_map: dict[str, Sequence[str]] | None = None,
) -> pd.Series:
    """Mark cells inside a hand-drawn UMAP polygon. Cells outside are missing."""
    ring = closed_polygon(vertices)
    inside = umap_polygon_mask(umap_coords, ring)
    return _region_labels(
        umap_coords,
        inside,
        label=label,
        cluster_labels=cluster_labels,
        clusters=clusters,
        pool_map=pool_map,
        header=f"UMAP lasso vertices: {len(ring) - 1}",
        empty_message="No cells inside the lasso.",
    )


def plot_umap_box(
    umap_coords: pd.DataFrame,
    x,
    y,
    cluster_labels: pd.Series,
    *,
    clusters: Sequence[str] | None = None,
    keep_files: Sequence[str] | None = None,
    save: str | Path | None = None,
    point_size: float = 10.0,
    title: str | None = None,
    show: bool = True,
) -> None:
    """Draw the existing UMAP with a rectangle. Cells outside the box are gray.

    Cells inside keep their Louvain color, so a visual cloud that mixes several
    automatic clusters stays visible as one selected set.
    """
    inside = umap_box_mask(umap_coords, x, y)
    aligned = cluster_labels.reindex(umap_coords.index).astype(str)
    if clusters is not None:
        inside = inside & aligned.isin([str(c) for c in clusters])
    shown = aligned.where(inside)
    if keep_files is not None:
        filter_by_files(umap_coords, keep_files)
        in_focus = pd.Series(
            umap_coords.index.get_level_values("File").astype(str).isin(
                [str(f) for f in keep_files]
            ),
            index=umap_coords.index,
        )
        shown = shown.where(in_focus)
    shown = shown.mask(shown.isin(["nan", "None", ""]))
    metadata = pd.DataFrame({"cluster": shown.to_numpy()}, index=umap_coords.index)
    xmin, xmax, ymin, ymax = umap_box_limits(x, y)
    save_embedding_plot(
        umap_coords,
        metadata=metadata,
        color_by="cluster",
        path=save,
        figsize=(8, 8),
        point_size=float(point_size),
        alpha=0.7,
        title=title or "UMAP box",
        xlabel="UMAP_1",
        ylabel="UMAP_2",
        color_order=list_clusters(cluster_labels),
        box=(xmin, xmax, ymin, ymax),
        show=show,
    )


def plot_umap_polygon(
    umap_coords: pd.DataFrame,
    vertices,
    cluster_labels: pd.Series,
    *,
    clusters: Sequence[str] | None = None,
    keep_files: Sequence[str] | None = None,
    save: str | Path | None = None,
    point_size: float = 10.0,
    title: str | None = None,
    show: bool = True,
) -> None:
    """Draw the existing UMAP with the lasso. Cells outside it are gray."""
    ring = closed_polygon(vertices)
    inside = umap_polygon_mask(umap_coords, ring)
    aligned = cluster_labels.reindex(umap_coords.index).astype(str)
    if clusters is not None:
        inside = inside & aligned.isin([str(c) for c in clusters])
    shown = aligned.where(inside)
    if keep_files is not None:
        filter_by_files(umap_coords, keep_files)
        in_focus = pd.Series(
            umap_coords.index.get_level_values("File").astype(str).isin(
                [str(f) for f in keep_files]
            ),
            index=umap_coords.index,
        )
        shown = shown.where(in_focus)
    shown = shown.mask(shown.isin(["nan", "None", ""]))
    metadata = pd.DataFrame({"cluster": shown.to_numpy()}, index=umap_coords.index)
    save_embedding_plot(
        umap_coords,
        metadata=metadata,
        color_by="cluster",
        path=save,
        figsize=(8, 8),
        point_size=float(point_size),
        alpha=0.7,
        title=title or "UMAP lasso",
        xlabel="UMAP_1",
        ylabel="UMAP_2",
        color_order=list_clusters(cluster_labels),
        polygon=ring,
        show=show,
    )


def _gated_feature_values(
    data: AnalysisData,
    cluster_labels: pd.Series,
    cluster: str,
    feature,
) -> tuple[object, np.ndarray]:
    """Finite intensities of ``feature`` inside ``cluster``."""
    cid = str(cluster)
    labels_all = cluster_labels.astype(str)
    available = list_clusters(labels_all)
    if cid not in set(available):
        raise ValueError(f"cluster {cid!r} not found. Available: {available}")
    col = _resolve_feature(data.expr.columns, feature)
    values = data.expr[col].reindex(cluster_labels.index).astype(float).to_numpy()
    use = (labels_all == cid).to_numpy() & np.isfinite(values)
    if not use.any():
        raise ValueError(f"No finite values of {col} in cluster {cid}.")
    return col, values[use]


def _cutoff_from_values(
    used: np.ndarray,
    cutoff: float | None,
    cutoff_quantile: float | None,
    cutoff_method: str | None = None,
) -> tuple[float, str]:
    if cutoff is not None:
        value = float(cutoff)
        if not np.isfinite(value):
            raise ValueError(f"cutoff must be finite, got {cutoff!r}.")
        return value, cutoff_method or "manual"
    q = 0.5 if cutoff_quantile is None else float(cutoff_quantile)
    if not np.isfinite(q) or not 0.0 < q < 1.0:
        raise ValueError(f"cutoff_quantile must be between 0 and 1, got {cutoff_quantile!r}.")
    value = float(np.quantile(used, q))
    if abs(q - 0.5) < 1e-12:
        return value, "median"
    return value, f"quantile {q:g}"


def _cutoff_from_rule(used: np.ndarray, rule) -> tuple[float, str]:
    """Named cutoff: median, quartile, valley, or a quantile in (0, 1)."""
    if isinstance(rule, (int, float)) and not isinstance(rule, bool):
        return _cutoff_from_values(used, None, float(rule))
    name = str(rule).strip().lower()
    if name in {"median", "中位数"}:
        return _cutoff_from_values(used, None, 0.5)
    if name in {"quartile", "下四分位数", "q25"}:
        value, _method = _cutoff_from_values(used, None, 0.25)
        return value, "quartile"
    if name in {"valley", "分布谷底"}:
        valley = _valley_cutoff(used)
        if valley is None:
            raise ValueError(
                "中位数下方没有明显的谷。把 cutoff_rule 改成 'quartile'，或写成一个分位数，例如 0.2。"
            )
        return float(valley), "valley"
    raise ValueError(
        "cutoff_rule 只能是 'median'、'quartile'、'valley'，或 0 到 1 之间的分位数，例如 0.2。"
    )


def _valley_cutoff(used: np.ndarray) -> float | None:
    """Histogram valley below the median, if the dip is deep enough to trust."""
    used = np.asarray(used, dtype=float)
    used = used[np.isfinite(used)]
    if used.size < 40 or np.unique(used).size < 4:
        return None
    median = float(np.median(used))
    n_bins = int(np.clip(np.sqrt(used.size), 20, 50))
    counts, edges = np.histogram(used, bins=n_bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    smooth = np.convolve(counts.astype(float), np.array([1.0, 2.0, 1.0]) / 4.0, mode="same")
    best: tuple[float, float] | None = None
    for i in range(1, len(smooth) - 1):
        if centers[i] >= median:
            continue
        if smooth[i] > smooth[i - 1] or smooth[i] > smooth[i + 1]:
            continue
        left_peak = float(smooth[:i].max())
        right_peak = float(smooth[i + 1 :].max())
        shoulder = min(left_peak, right_peak)
        if shoulder <= 0:
            continue
        depth = (shoulder - float(smooth[i])) / shoulder
        if depth < 0.2:
            continue
        if best is None or depth > best[0]:
            best = (depth, float(centers[i]))
    if best is None:
        return None
    return best[1]


def cutoff_reference_table(used: np.ndarray) -> pd.DataFrame:
    """Quantile cutoffs and, when present, a histogram valley below the median."""
    used = np.asarray(used, dtype=float)
    rows = []
    for q, name in (
        (0.10, "quantile 0.1"),
        (0.20, "quantile 0.2"),
        (0.25, "quantile 0.25"),
        (0.30, "quantile 0.3"),
        (0.40, "quantile 0.4"),
        (0.50, "median"),
    ):
        cutoff = float(np.quantile(used, q))
        n_low = int((used <= cutoff).sum())
        rows.append(
            {
                "method": name,
                "cutoff": cutoff,
                "n_low": n_low,
                "pct_low": n_low / used.size,
                "n_high": int(used.size - n_low),
                "pct_high": (used.size - n_low) / used.size,
            }
        )
    valley = _valley_cutoff(used)
    if valley is not None:
        n_low = int((used <= valley).sum())
        rows.append(
            {
                "method": "valley",
                "cutoff": valley,
                "n_low": n_low,
                "pct_low": n_low / used.size,
                "n_high": int(used.size - n_low),
                "pct_high": (used.size - n_low) / used.size,
            }
        )
    return pd.DataFrame(rows)


class FeatureCutoffChoice:
    """Cutoff selected in the notebook. Updated live by the widget."""

    cutoff: float
    method: str

    def __init__(self, cutoff: float, method: str):
        self.cutoff = float(cutoff)
        self.method = str(method)

    def __repr__(self) -> str:
        return f"FeatureCutoffChoice(cutoff={self.cutoff:g}, method={self.method!r})"


def _draw_cutoff_hist(used: np.ndarray, cutoff: float, method: str) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.hist(used, bins=40, color="#4c72b0", alpha=0.9)
    ax.axvline(cutoff, color="black", lw=1.6, label=f"{method} = {cutoff:.4g}")
    median = float(np.median(used))
    if abs(median - cutoff) > 1e-8:
        ax.axvline(median, color="0.35", ls="--", lw=1.1, label=f"median = {median:.4g}")
    ax.set_xlabel("intensity")
    ax.set_ylabel("cells")
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def select_feature_cutoff(
    data: AnalysisData,
    cluster_labels: pd.Series,
    cluster: str,
    feature,
) -> FeatureCutoffChoice:
    """Notebook control for the high/low cutoff inside one gated group.

    Shows the intensity histogram and a quantile table. Choose the median,
    the lower quartile, a valley below the median, or a custom quantile.
    The returned object updates as the control changes; run the split cell
    after choosing.
    """
    _col, used = _gated_feature_values(data, cluster_labels, cluster, feature)
    table = cutoff_reference_table(used)
    print(f"{_col} inside {cluster}: n={used.size}")
    print("小于等于 cutoff 为 low。分位数调低，low 会变少。")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    valley = _valley_cutoff(used)
    if valley is None:
        print("中位数下方没有明显的谷。可以用下四分位数，或拖动分位数。")
    else:
        pct = float((used <= valley).mean())
        print(f"中位数下方的谷在 {valley:.4g}，大约 {pct:.0%} 为 low。")

    choice = FeatureCutoffChoice(float(np.quantile(used, 0.5)), "median")
    try:
        import ipywidgets as widgets
        from IPython.display import display
    except ImportError:
        print("ipywidgets is unavailable. Pass cutoff= or cutoff_quantile= to the split.")
        return choice

    options = ["中位数", "下四分位数", "自定义分位数"]
    if valley is not None:
        options.insert(2, "分布谷底")
    radio = widgets.RadioButtons(options=options, value="中位数", description="cutoff")
    slider = widgets.FloatSlider(
        value=0.25,
        min=0.05,
        max=0.50,
        step=0.01,
        description="分位数",
        disabled=True,
        readout_format=".2f",
    )
    status = widgets.HTML()
    out = widgets.Output()

    def _apply(_change=None) -> None:
        name = radio.value
        slider.disabled = name != "自定义分位数"
        if name == "中位数":
            cutoff, method = float(np.quantile(used, 0.5)), "median"
        elif name == "下四分位数":
            cutoff, method = float(np.quantile(used, 0.25)), "quantile 0.25"
        elif name == "分布谷底":
            cutoff, method = float(valley), "valley"
        else:
            q = float(slider.value)
            cutoff, method = float(np.quantile(used, q)), f"quantile {q:.2f}"
        choice.cutoff = cutoff
        choice.method = method
        n_low = int((used <= cutoff).sum())
        status.value = (
            f"cutoff = {cutoff:.4g}（{method}）。"
            f"圈内 low {n_low}/{used.size} = {n_low / used.size:.0%}，"
            f"high {used.size - n_low}/{used.size} = {(used.size - n_low) / used.size:.0%}。"
            "选好后运行下一格。"
        )
        with out:
            out.clear_output(wait=True)
            _draw_cutoff_hist(used, cutoff, method)

    radio.observe(_apply, names="value")
    slider.observe(_apply, names="value")
    _apply()
    display(widgets.VBox([radio, slider, status, out]))
    return choice


def split_cluster_by_feature(
    data: AnalysisData,
    cluster_labels: pd.Series,
    cluster: str,
    feature,
    pool_map: dict[str, Sequence[str]],
    *,
    allowed_files: Sequence[str] | None = None,
    cutoff: float | None = None,
    cutoff_quantile: float | None = None,
    cutoff_method: str | None = None,
    cutoff_rule: str | float | None = None,
) -> ClusterSubtypeSplit:
    """Split ``cluster`` by ``feature`` and tally pool proportions.

    Default cutoff is the median inside the cluster. ``cutoff_rule`` can be
    ``"median"``, ``"quartile"``, ``"valley"``, or a quantile such as ``0.2``.
    An explicit ``cutoff`` or ``cutoff_quantile`` overrides that rule. Cells strictly
    above the cutoff are high; cells at or below it are low. When the cutoff is
    0, undetected cells are low and any positive signal is high.

    For each pool, the denominator is cells from that pool that land in the
    cluster and have a finite value. ``pct_high`` and ``pct_low`` are fractions
    of that denominator.
    """
    cid = str(cluster)
    labels_all = cluster_labels.astype(str)
    available = list_clusters(labels_all)
    if cid not in set(available):
        raise ValueError(f"cluster {cid!r} not found. Available: {available}")

    file_to_pool = _file_to_pool(pool_map, allowed_files)
    col, _used = _gated_feature_values(data, cluster_labels, cid, feature)
    low_label, high_label = _subtype_names(col)
    if cutoff is None and cutoff_quantile is None and cutoff_rule is not None:
        cutoff, cutoff_method = _cutoff_from_rule(_used, cutoff_rule)
    else:
        cutoff, cutoff_method = _cutoff_from_values(
            _used, cutoff, cutoff_quantile, cutoff_method
        )

    values = data.expr[col].reindex(cluster_labels.index).astype(float).to_numpy()
    in_cluster = (labels_all == cid).to_numpy()
    finite = np.isfinite(values)
    use = in_cluster & finite
    high_mask = use & (values > cutoff)
    low_mask = use & (values <= cutoff)

    subtype = pd.Series(pd.NA, index=cluster_labels.index, dtype="object", name="subtype")
    subtype.iloc[np.flatnonzero(high_mask)] = high_label
    subtype.iloc[np.flatnonzero(low_mask)] = low_label

    n_high_all = int(high_mask.sum())
    n_low_all = int(low_mask.sum())
    n_nonfinite = int((in_cluster & ~finite).sum())
    if n_high_all == 0:
        print(
            f"All finite values in cluster {cid} are <= cutoff {cutoff}; "
            "every labeled cell is low."
        )

    files = pd.Series(
        cluster_labels.index.get_level_values("File").astype(str),
        index=cluster_labels.index,
    )
    pool_of = files.map(file_to_pool)
    rows = []
    empty = []
    for pool_name in pool_map:
        in_pool = (pool_of == str(pool_name)).to_numpy() & use
        n_high = int((in_pool & high_mask).sum())
        n_low = int((in_pool & low_mask).sum())
        n = n_high + n_low
        if n == 0:
            empty.append(str(pool_name))
            pct_high = pct_low = np.nan
        else:
            pct_high = n_high / n
            pct_low = n_low / n
        rows.append(
            {
                "pool": str(pool_name),
                "n_in_cluster": n,
                "n_high": n_high,
                "n_low": n_low,
                "pct_high": pct_high,
                "pct_low": pct_low,
            }
        )
    summary = pd.DataFrame(rows)

    print(f"cluster {cid} split by {col}")
    print(f"cutoff ({cutoff_method}) = {cutoff}")
    if cutoff == 0:
        print("cutoff is 0: undetected cells are low, any positive signal is high.")
    print(
        f"cluster-wide: n_high={n_high_all} n_low={n_low_all} n_nonfinite={n_nonfinite}"
    )
    if empty:
        print(f"No cells in cluster {cid} for pool(s) {empty}.")
    print(summary.to_string(index=False))

    return ClusterSubtypeSplit(
        cluster=cid,
        feature=col,
        low_label=low_label,
        high_label=high_label,
        cutoff=cutoff,
        cutoff_method=cutoff_method,
        labels=subtype,
        summary=summary,
    )


def plot_subtype_umap(
    umap_coords: pd.DataFrame,
    split: ClusterSubtypeSplit,
    *,
    keep_files: Sequence[str] | None = None,
    box: tuple[float, float, float, float] | None = None,
    polygon=None,
    save: str | Path | None = None,
    point_size: float = 10.0,
    title: str | None = None,
    show: bool = True,
) -> None:
    """Color the existing UMAP by high/low inside the split cluster.

    Coordinates are not recomputed. Cells outside the cluster are gray.
    ``keep_files`` also grays cells from other files, same as the focus UMAPs.
    """
    if umap_coords.empty or umap_coords.shape[1] < 2:
        raise ValueError("umap_coords must be a non-empty DataFrame with at least 2 columns.")
    aligned = split.labels.reindex(umap_coords.index)
    if keep_files is not None:
        filter_by_files(umap_coords, keep_files)
        in_focus = pd.Series(
            umap_coords.index.get_level_values("File").astype(str).isin(
                [str(f) for f in keep_files]
            ),
            index=umap_coords.index,
        )
        aligned = aligned.where(in_focus)
    metadata = pd.DataFrame({"subtype": aligned.to_numpy()}, index=umap_coords.index)
    save_embedding_plot(
        umap_coords,
        metadata=metadata,
        color_by="subtype",
        path=save,
        figsize=(8, 8),
        point_size=float(point_size),
        alpha=0.7,
        title=title or f"UMAP cluster {split.cluster} by {split.feature}",
        xlabel="UMAP_1",
        ylabel="UMAP_2",
        color_order=[split.low_label, split.high_label],
        box=box,
        polygon=None if polygon is None else closed_polygon(polygon),
        show=show,
    )


def _aligned_subtype_labels(
    umap_coords: pd.DataFrame,
    split: ClusterSubtypeSplit,
    keep_files: Sequence[str] | None,
) -> pd.Series:
    aligned = split.labels.reindex(umap_coords.index)
    if keep_files is not None:
        filter_by_files(umap_coords, keep_files)
        in_focus = pd.Series(
            umap_coords.index.get_level_values("File").astype(str).isin(
                [str(f) for f in keep_files]
            ),
            index=umap_coords.index,
        )
        aligned = aligned.where(in_focus)
    return aligned


def _embedding_xy(umap_coords: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if umap_coords.empty or umap_coords.shape[1] < 2:
        raise ValueError("umap_coords must be a non-empty DataFrame with at least 2 columns.")
    coords = umap_coords.iloc[:, :2].to_numpy(dtype=float)
    finite = np.isfinite(coords).all(axis=1)
    if not finite.any():
        raise ValueError("No finite UMAP coordinates.")
    return coords, finite


def _axis_pad(values: np.ndarray) -> tuple[float, float]:
    lo = float(values.min())
    hi = float(values.max())
    pad = (hi - lo) * 0.04
    if pad == 0:
        pad = 0.5
    return lo - pad, hi + pad


def _add_polygon(ax, polygon) -> None:
    if polygon is None:
        return
    from matplotlib.patches import Polygon as MplPolygon

    ring = closed_polygon(polygon)
    ax.add_patch(
        MplPolygon(
            ring[:, :2],
            closed=True,
            fill=False,
            edgecolor="black",
            linewidth=1.5,
            linestyle="--",
            zorder=5,
        )
    )


def _save_shown_figure(fig, save: str | Path | None, show: bool) -> None:
    if save is not None:
        out_path = Path(save)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"saved {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_subtype_umap_panels(
    umap_coords: pd.DataFrame,
    split: ClusterSubtypeSplit,
    *,
    keep_files: Sequence[str] | None = None,
    polygon=None,
    save: str | Path | None = None,
    point_size: float = 10.0,
    title: str | None = None,
    show: bool = True,
) -> None:
    """Two UMAPs: one draws only low, the other only high. The other class is gray."""
    coords, finite = _embedding_xy(umap_coords)
    aligned = _aligned_subtype_labels(umap_coords, split, keep_files)
    labels = [split.low_label, split.high_label]
    colors = [plt.cm.tab10(0), plt.cm.tab10(1)]
    gray = "#cccccc"
    xlim = _axis_pad(coords[finite, 0])
    ylim = _axis_pad(coords[finite, 1])

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharex=True, sharey=True)
    for ax, label, color in zip(axes, labels, colors):
        show_mask = finite & aligned.eq(label).to_numpy()
        gray_mask = finite & ~show_mask
        if gray_mask.any():
            ax.scatter(
                coords[gray_mask, 0],
                coords[gray_mask, 1],
                c=gray,
                s=float(point_size),
                alpha=0.45,
                edgecolors="none",
                zorder=1,
            )
        if show_mask.any():
            ax.scatter(
                coords[show_mask, 0],
                coords[show_mask, 1],
                c=[color],
                s=float(point_size),
                alpha=0.7,
                edgecolors="none",
                zorder=2,
            )
        _add_polygon(ax, polygon)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(str(label))
        ax.set_xlabel("UMAP_1")
        ax.set_ylabel("UMAP_2")
    fig.suptitle(title or f"UMAP cluster {split.cluster} by {split.feature}")
    fig.tight_layout()
    _save_shown_figure(fig, save, show)


def _contour_one_class(ax, coords: np.ndarray, mask: np.ndarray, color, label: str) -> bool:
    from scipy.stats import gaussian_kde

    xy = coords[mask]
    if len(xy) < 5:
        print(f"Skipping density contour for {label}: only {len(xy)} cells.")
        return False
    try:
        kde = gaussian_kde(xy.T)
    except (np.linalg.LinAlgError, ValueError) as exc:
        print(f"Skipping density contour for {label}: {exc}")
        return False
    finite = np.isfinite(coords).all(axis=1)
    xmin, xmax = _axis_pad(coords[finite, 0])
    ymin, ymax = _axis_pad(coords[finite, 1])
    xx, yy = np.meshgrid(
        np.linspace(xmin, xmax, 160),
        np.linspace(ymin, ymax, 160),
    )
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    peak = float(np.nanmax(zz))
    if not np.isfinite(peak) or peak <= 0:
        print(f"Skipping density contour for {label}: density is empty.")
        return False
    levels = peak * np.array([0.2, 0.4, 0.6, 0.8])
    ax.contour(xx, yy, zz, levels=levels, colors=[color], linewidths=1.3, zorder=3)
    return True


def plot_subtype_umap_density(
    umap_coords: pd.DataFrame,
    split: ClusterSubtypeSplit,
    *,
    keep_files: Sequence[str] | None = None,
    polygon=None,
    save: str | Path | None = None,
    point_size: float = 10.0,
    title: str | None = None,
    show: bool = True,
) -> None:
    """Gray UMAP with a density contour for low and another for high."""
    from matplotlib.lines import Line2D

    coords, finite = _embedding_xy(umap_coords)
    aligned = _aligned_subtype_labels(umap_coords, split, keep_files)
    labels = [split.low_label, split.high_label]
    colors = [plt.cm.tab10(0), plt.cm.tab10(1)]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(
        coords[finite, 0],
        coords[finite, 1],
        c="#cccccc",
        s=float(point_size),
        alpha=0.45,
        edgecolors="none",
        zorder=1,
    )
    drawn = []
    for label, color in zip(labels, colors):
        mask = finite & aligned.eq(label).to_numpy()
        if _contour_one_class(ax, coords, mask, color, str(label)):
            drawn.append((str(label), color))
    _add_polygon(ax, polygon)
    ax.set_xlim(_axis_pad(coords[finite, 0]))
    ax.set_ylim(_axis_pad(coords[finite, 1]))
    ax.set_xlabel("UMAP_1")
    ax.set_ylabel("UMAP_2")
    ax.set_title(title or f"UMAP density cluster {split.cluster} by {split.feature}")
    if drawn:
        ax.legend(
            handles=[Line2D([0], [0], color=color, lw=1.6, label=label) for label, color in drawn],
            frameon=True,
            loc="best",
            title="subtype",
        )
    fig.tight_layout()
    _save_shown_figure(fig, save, show)


def plot_subtype_pool_bars(
    split: ClusterSubtypeSplit,
    *,
    save: str | Path | None = None,
    show: bool = True,
) -> None:
    """Stacked percent bars of high vs low within each pool, inside the cluster."""
    summary = split.summary
    pools = summary["pool"].astype(str).tolist()
    n = summary["n_in_cluster"].to_numpy()
    pct_low = summary["pct_low"].to_numpy(dtype=float) * 100.0
    pct_high = summary["pct_high"].to_numpy(dtype=float) * 100.0
    pct_low = np.where(np.isfinite(pct_low), pct_low, 0.0)
    pct_high = np.where(np.isfinite(pct_high), pct_high, 0.0)

    low_color = plt.cm.tab10(0)
    high_color = plt.cm.tab10(1)
    fig, ax = plt.subplots(figsize=(max(4.5, 1.4 * len(pools) + 1.5), 4.5))
    x = np.arange(len(pools))
    ax.bar(x, pct_low, color=low_color, width=0.7, label=split.low_label)
    ax.bar(x, pct_high, bottom=pct_low, color=high_color, width=0.7, label=split.high_label)
    for i, count in enumerate(n):
        if int(count) == 0:
            ax.text(i, 2, "n=0", ha="center", va="bottom", fontsize=8, color="0.35")
            continue
        if pct_low[i] >= 8:
            ax.text(i, pct_low[i] / 2, f"{pct_low[i]:.0f}%", ha="center", va="center", fontsize=8)
        if pct_high[i] >= 8:
            ax.text(
                i,
                pct_low[i] + pct_high[i] / 2,
                f"{pct_high[i]:.0f}%",
                ha="center",
                va="center",
                fontsize=8,
            )
        ax.text(i, 102, f"n={int(count)}", ha="center", va="bottom", fontsize=8, color="0.25")
    ax.set_xticks(x)
    ax.set_xticklabels(pools)
    ax.set_ylabel("percent of pool cells in cluster")
    ax.set_ylim(0, 118)
    ax.set_title(
        f"cluster {split.cluster} by {split.feature}  ({split.cutoff_method} {split.cutoff:g})"
    )
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    if save is not None:
        out_path = Path(save)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        print(f"saved {out_path}")
    if show:
        plt.show()
    plt.close(fig)
