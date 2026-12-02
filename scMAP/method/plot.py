from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _label_sort_key(label) -> tuple:
    text = str(label)
    try:
        return (0, int(text))
    except (TypeError, ValueError):
        return (1, text)


def save_embedding_plot(
    embedding: pd.DataFrame,
    metadata: pd.DataFrame | None = None,
    color_by: str | None = None,
    path: str | Path | None = None,
    figsize: tuple[float, float] = (8, 8),
    point_size: float = 5.0,
    alpha: float = 0.6,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    color_order: list | tuple | None = None,
    box: tuple[float, float, float, float] | None = None,
    polygon=None,
    show: bool | None = None,
) -> None:
    """Save an embedding plot (PCA or UMAP) as PNG.

    Args:
        embedding: DataFrame with shape (n_cells, 2), columns are coordinate axes.
                 Index should be cell identifiers.
        metadata: Optional DataFrame with metadata for each cell. Should share
                 the same index as embedding for proper alignment.
        color_by: Coloring strategy:
                 - None: Single color for all points
                 - 'cluster': Color by cluster labels (requires 'cluster' column in metadata)
                 - 'file' or 'sample': Color by file/sample labels
                 - Any other string: Interpreted as a column name in metadata
        path: Output file path. If None, plot is shown but not saved.
        figsize: Figure size in inches (width, height).
        point_size: Size of scatter points.
        alpha: Transparency of points (0-1).
        title: Plot title. If None, uses a default title.
        xlabel: X-axis label. If None, uses first column name.
        ylabel: Y-axis label. If None, uses second column name.
    """
    if embedding.empty or embedding.shape[1] < 2:
        raise ValueError('embedding must be a non-empty DataFrame with at least 2 columns')

    # Ensure we have 2D coordinates
    coords = embedding.iloc[:, :2].to_numpy(dtype=float)
    valid_mask = np.isfinite(coords).all(axis=1)

    if not valid_mask.any():
        raise ValueError('No valid (non-NaN) coordinates found in embedding')

    # Prepare colors
    colors = None
    legend_labels = None
    labels = None

    if color_by is None:
        # Single color
        colors = 'steelblue'
    else:
        # Determine the coloring column
        color_column = None
        if metadata is not None and not metadata.empty:
            if color_by.lower() in ('cluster', 'clusters', 'cell_type', 'celltype'):
                # Try common cluster column names
                for col in ['cluster', 'clusters', 'Cluster', 'Clusters',
                           'cell_type', 'celltype', 'CellType', 'cell_type']:
                    if col in metadata.columns:
                        color_column = col
                        break
            elif color_by.lower() in ('file', 'sample', 'source', 'batch'):
                # Try common file/sample column names
                for col in ['file', 'File', 'sample', 'Sample', 'source', 'Source',
                           'batch', 'Batch']:
                    if col in metadata.columns:
                        color_column = col
                        break
            else:
                # Use the provided column name directly
                if color_by in metadata.columns:
                    color_column = color_by

        if color_column is not None:
            # Align metadata with embedding index
            aligned_meta = metadata.reindex(embedding.index)
            labels = aligned_meta[color_column]

            present = [x for x in labels.dropna().unique().tolist()]
            if color_order is not None:
                palette_labels = list(color_order)
                extra = [x for x in present if x not in set(palette_labels)]
                palette_labels = palette_labels + extra
            else:
                palette_labels = sorted(present, key=_label_sort_key)

            n_labels = len(palette_labels)
            if n_labels <= 10:
                cmap = plt.cm.tab10
            elif n_labels <= 20:
                cmap = plt.cm.tab20
            else:
                from matplotlib.colors import ListedColormap
                cmap = ListedColormap(
                    list(plt.cm.tab20.colors) + list(plt.cm.tab20b.colors)
                )

            color_map = {label: cmap(i % cmap.N) for i, label in enumerate(palette_labels)}
            present_set = {str(x) for x in present}
            legend_labels = [lab for lab in palette_labels if str(lab) in present_set]
        else:
            # Fallback to single color if column not found
            colors = 'steelblue'

    # Create the plot
    fig, ax = plt.subplots(figsize=figsize)

    if isinstance(colors, str):
        ax.scatter(coords[valid_mask, 0], coords[valid_mask, 1],
                  c=colors, s=point_size, alpha=alpha, edgecolors='none')
    elif labels is not None and legend_labels is not None:
        from matplotlib.colors import to_rgba

        gray_mask = valid_mask & labels.isna().to_numpy()
        if gray_mask.any():
            ax.scatter(
                coords[gray_mask, 0],
                coords[gray_mask, 1],
                c=[to_rgba("#cccccc")],
                s=point_size,
                alpha=min(float(alpha), 0.45),
                edgecolors="none",
            )
        for lbl in legend_labels:
            mask = valid_mask & labels.eq(lbl).to_numpy()
            if not mask.any():
                continue
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                c=[to_rgba(color_map[lbl])],
                s=point_size,
                alpha=alpha,
                edgecolors="none",
            )
    else:
        ax.scatter(coords[valid_mask, 0], coords[valid_mask, 1],
                  c="steelblue", s=point_size, alpha=alpha, edgecolors="none")

    # Set labels and title
    ax.set_xlabel(xlabel if xlabel else str(embedding.columns[0]))
    ax.set_ylabel(ylabel if ylabel else str(embedding.columns[1]))
    ax.set_title(title if title else 'Embedding Plot')

    # Add legend if coloring by category
    if legend_labels is not None and len(legend_labels) > 1:
        # Create custom legend handles
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=color_map.get(label, '#cccccc'),
                  edgecolor='none', label=str(label))
            for label in legend_labels
        ]
        ax.legend(handles=legend_elements, title=color_column or color_by,
                 loc='best', frameon=True, fancybox=True, shadow=False)

    if box is not None:
        from matplotlib.patches import Rectangle

        x0, x1, y0, y1 = (float(v) for v in box)
        ax.add_patch(
            Rectangle(
                (min(x0, x1), min(y0, y1)),
                abs(x1 - x0),
                abs(y1 - y0),
                fill=False,
                edgecolor="black",
                linewidth=1.5,
                linestyle="--",
                zorder=5,
            )
        )

    if polygon is not None:
        from matplotlib.patches import Polygon as MplPolygon

        poly = np.asarray(polygon, dtype=float)
        if poly.ndim != 2 or poly.shape[0] < 3 or poly.shape[1] < 2:
            raise ValueError("polygon must have at least 3 (x, y) vertices.")
        ax.add_patch(
            MplPolygon(
                poly[:, :2],
                closed=True,
                fill=False,
                edgecolor="black",
                linewidth=1.5,
                linestyle="--",
                zorder=5,
            )
        )

    plt.tight_layout()

    if path is not None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=200, bbox_inches='tight')
    if show is None:
        show = path is None
    if show:
        plt.show()
    plt.close()


def save_umap_feature_plot(
    embedding: pd.DataFrame,
    values: pd.Series,
    path: str | Path | None = None,
    figsize: tuple[float, float] = (8, 8),
    point_size: float = 5.0,
    alpha: float = 0.8,
    cmap: str = "viridis",
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    log_color: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    highlight: pd.Series | None = None,
    gray_color: str = "#cccccc",
    show: bool | None = None,
) -> None:
    """UMAP scatter colored by continuous expression (FeaturePlot-like).

    Parameters
    ----------
    embedding : DataFrame
        Cell coordinates (≥2 columns); uses first two columns as x/y.
    values : Series
        One value per cell; aligned to ``embedding.index`` (missing → NaN).
    log_color : bool
        If True, plot ``log10(value + epsilon)`` with epsilon = half-min positive over finite values.
    highlight : Series, optional
        Boolean mask aligned to ``embedding.index``. False/missing cells are
        drawn in ``gray_color``; True cells keep the intensity colormap.
    """
    if embedding.empty or embedding.shape[1] < 2:
        raise ValueError("embedding must be a non-empty DataFrame with at least 2 columns")

    coords = embedding.iloc[:, :2].to_numpy(dtype=float)
    valid_xy = np.isfinite(coords).all(axis=1)

    aligned = values.reindex(embedding.index).to_numpy(dtype=float)
    color_vals = aligned.astype(float)

    if log_color:
        finite_pos = color_vals[np.isfinite(color_vals) & (color_vals > 0)]
        eps = float(np.min(finite_pos) / 2.0) if finite_pos.size > 0 else 1e-12
        with np.errstate(divide="ignore"):
            color_vals = np.log10(np.maximum(color_vals, 0.0) + eps)

    if highlight is None:
        highlight_mask = np.ones(len(embedding), dtype=bool)
    else:
        highlight_mask = (
            highlight.reindex(embedding.index).fillna(False).to_numpy(dtype=bool)
        )

    gray_mask = valid_xy & ~highlight_mask
    plot_mask = valid_xy & highlight_mask & np.isfinite(color_vals)

    if not plot_mask.any():
        raise ValueError("No cells with finite UMAP coordinates and finite color values")

    fig, ax = plt.subplots(figsize=figsize)
    if gray_mask.any():
        ax.scatter(
            coords[gray_mask, 0],
            coords[gray_mask, 1],
            c=gray_color,
            s=point_size,
            alpha=min(alpha, 0.45),
            edgecolors="none",
        )
    sc = ax.scatter(
        coords[plot_mask, 0],
        coords[plot_mask, 1],
        c=color_vals[plot_mask],
        cmap=cmap,
        s=point_size,
        alpha=alpha,
        edgecolors="none",
        vmin=vmin,
        vmax=vmax,
    )
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xlabel(xlabel if xlabel else str(embedding.columns[0]))
    ax.set_ylabel(ylabel if ylabel else str(embedding.columns[1]))
    ax.set_title(title if title else "UMAP feature")
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    plt.tight_layout()

    if path is not None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
    if show is None:
        show = path is None
    if show:
        plt.show()
    plt.close()
