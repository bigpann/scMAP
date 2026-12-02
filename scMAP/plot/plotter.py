"""High-level facade tying together IO + statistics + plotting helpers.

Use this from the ``scMAP_plot.ipynb`` notebook::

    from scMAP.plot import MetaboPlotter
    mp = MetaboPlotter(output_dir, group_map, norm='tic')
    de = mp.volcano(group1='immune', group2='tumor', save='volcano.png')
    mp.heatmap(features=mp.select_top_features(de, top_n=30), save='heatmap.png')
    mp.boxplot(features=mp.select_top_features(de, top_n=6), save='box.png')
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .boxplot import plot_boxplot
from .heatmap import plot_heatmap
from .io import MetaboData
from .stats import differential_test, summarize_groups
from .volcano import compute_volcano_coordinates, plot_volcano

__all__ = ["MetaboPlotter"]


class MetaboPlotter:
    """Convenience wrapper around :class:`MetaboData` and the plotting helpers."""

    def __init__(
        self,
        output_dir: str | Path,
        group_map: dict[str, str],
        norm: str = "tic",
    ) -> None:
        self.data = MetaboData.from_output_dir(output_dir=output_dir, group_map=group_map, norm=norm)

    @property
    def output_dir(self) -> Path:
        return self.data.output_dir

    @property
    def norm(self) -> str:
        return self.data.norm

    @property
    def group_map(self) -> dict[str, str]:
        return self.data.group_map

    @property
    def norm_matrix(self) -> pd.DataFrame:
        """Merged per-file normalized matrix (cells x metabolites)."""
        return self.data.norm_matrix

    @property
    def scaled_matrix(self) -> pd.DataFrame:
        """Merged auto-scaled matrix (``merged_scaled_<norm>.csv``)."""
        return self.data.scaled_matrix

    def cell_groups(self, matrix: pd.DataFrame | None = None) -> pd.Series:
        return self.data.cell_groups(matrix=matrix)

    def volcano(
        self,
        group1: str,
        group2: str,
        *,
        test: str = "t",
        log2fc_cutoff: float = 1.0,
        p_cutoff: float = 0.05,
        use_adj: bool = True,
        label_top_n: int = 10,
        label_features: list | tuple | None = None,
        label_match_tol: float = 1e-6,
        label_fontsize: float = 8.0,
        zero_p_spread: float = 25.0,
        feature_match_tol: float | None = 1e-6,
        pseudo_bulk_by: str | None = None,
        agg: str = "mean",
        title: str | None = None,
        save: str | Path | None = None,
        dpi: int = 300,
    ) -> pd.DataFrame:
        """Run differential test + draw volcano. Returns the differential table.

        Set ``pseudo_bulk_by='File'`` to collapse each file to a sample (mean across cells)
        before testing — closer to the classic n=replicates metabolomics setting.
        """
        matrix = self.norm_matrix
        groups = self.cell_groups(matrix)

        if pseudo_bulk_by is not None:
            if pseudo_bulk_by != "File":
                raise ValueError("pseudo_bulk_by currently supports only 'File'.")
            files = matrix.index.get_level_values("File")
            if agg == "mean":
                bulk = matrix.groupby(files).mean()
            elif agg == "median":
                bulk = matrix.groupby(files).median()
            elif agg == "sum":
                bulk = matrix.groupby(files).sum()
            else:
                raise ValueError(f"Unsupported agg {agg!r}.")
            bulk_groups = pd.Series(bulk.index.map(self.group_map), index=bulk.index, name="group")
            g1 = bulk.loc[bulk_groups == group1]
            g2 = bulk.loc[bulk_groups == group2]
        else:
            g1 = matrix.loc[groups == group1]
            g2 = matrix.loc[groups == group2]

        if g1.empty:
            raise ValueError(f"Group {group1!r} has no cells.")
        if g2.empty:
            raise ValueError(f"Group {group2!r} has no cells.")

        de = differential_test(g1, g2, test=test)
        de["feature"] = self._snap_features_to_scaled(de["feature"], tol=feature_match_tol)

        sig_col = "p_adj_BH" if use_adj else "p_value"
        de["significant"] = (de[sig_col] < p_cutoff) & (de["log2FC"].abs() >= log2fc_cutoff)
        coords = compute_volcano_coordinates(de, use_adj=use_adj, zero_p_spread=zero_p_spread)
        de["volcano_x"] = coords["volcano_x"]
        de["volcano_y"] = coords["volcano_y"]
        de["is_zero_p"] = coords["is_zero_p"]
        de = de.sort_values(["significant", sig_col], ascending=[False, True]).reset_index(drop=True)

        plot_volcano(
            de,
            log2fc_cutoff=log2fc_cutoff,
            p_cutoff=p_cutoff,
            use_adj=use_adj,
            label_top_n=label_top_n,
            label_features=label_features,
            label_match_tol=label_match_tol,
            label_fontsize=label_fontsize,
            zero_p_spread=zero_p_spread,
            title=title or f"{group1} vs {group2}",
            save=self._normalize_figure_save_path(save),
            dpi=dpi,
        )
        return de

    def _snap_features_to_scaled(self, features: pd.Series, tol: float | None = 1e-6) -> pd.Series:
        """Snap feature m/z values to scaled matrix column labels within tolerance.

        This keeps the volcano table's ``feature`` values consistent with
        ``scaled_matrix.columns`` so they can be copied directly into heatmap inputs.
        """
        if tol is None:
            return features

        try:
            feat_vals = np.asarray(features.to_numpy(dtype=float), dtype=float)
            ref_vals = np.asarray(self.scaled_matrix.columns.to_numpy(dtype=float), dtype=float)
        except Exception:
            return features

        if ref_vals.size == 0:
            return features

        order = np.argsort(ref_vals)
        ref_sorted = ref_vals[order]

        snapped = feat_vals.copy()
        idx = np.searchsorted(ref_sorted, feat_vals, side="left")

        left_ok = idx > 0
        right_ok = idx < ref_sorted.size

        left_idx = np.clip(idx - 1, 0, ref_sorted.size - 1)
        right_idx = np.clip(idx, 0, ref_sorted.size - 1)

        left_diff = np.abs(feat_vals - ref_sorted[left_idx])
        right_diff = np.abs(feat_vals - ref_sorted[right_idx])

        choose_right = right_diff < left_diff
        best_idx = np.where(choose_right, right_idx, left_idx)

        # Boundary handling where only one side is valid
        best_idx = np.where(~left_ok & right_ok, right_idx, best_idx)
        best_idx = np.where(left_ok & ~right_ok, left_idx, best_idx)

        best_val = ref_sorted[best_idx]
        best_diff = np.abs(feat_vals - best_val)
        mask = best_diff <= float(tol)
        snapped[mask] = best_val[mask]

        return pd.Series(snapped, index=features.index, name=features.name)

    @staticmethod
    def _normalize_figure_save_path(save: str | Path | None) -> str | Path | None:
        """Normalize figure output path to SVG when a raster extension is given."""
        if save is None:
            return None
        p = Path(save)
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
            p = p.with_suffix(".svg")
        return p

    @staticmethod
    def select_top_features(
        de_table: pd.DataFrame,
        top_n: int = 30,
        by: str = "p_adj_BH",
        require_significant: bool = False,
    ) -> list:
        """Return the top-``n`` features from a volcano table sorted by ``by`` ascending.

        If fewer than ``top_n`` rows are available, returns all of them.
        """
        if by not in de_table.columns:
            raise ValueError(f"Column {by!r} not in de_table.")
        df = de_table
        if require_significant and "significant" in df.columns:
            df = df[df["significant"]]
            if df.empty:
                return []
        df = df.sort_values(by, ascending=True)
        return df["feature"].head(top_n).tolist()

    def heatmap(
        self,
        features: Iterable,
        *,
        aggregate: bool = True,
        aggregate_method: str = "mean",
        cluster_rows: bool = True,
        cluster_cols: bool = True,
        show_row_dendrogram: bool | None = None,
        show_col_dendrogram: bool | None = None,
        cell_group_strip: bool = True,
        method: str = "ward",
        metric: str = "euclidean",
        show_row_labels: bool | None = None,
        show_col_labels: bool = True,
        vmin: float | None = -2.0,
        vmax: float | None = 2.0,
        cmap: str = "RdBu_r",
        title: str | None = None,
        figsize: tuple[float, float] | None = None,
        save: str | Path | None = None,
        dpi: int = 300,
        save_pad_inches: float = 0.2,
        max_rows: int | None = 3000,
        random_state: int | None = 0,
    ):
        """Draw a heatmap from the scaled matrix.

        ``aggregate=True`` collapses cells to one row per group (mean / median / sum).
        ``aggregate=False`` keeps each cell as its own row.

        For cell-level maps, defaults match common heatmap tools: Euclidean + Ward
        ordering with row/column dendrograms, and a color strip for biological
        group (``cell_group_strip=True``) when ``aggregate=False``.
        When ``aggregate=True``, dendrograms default off for a compact layout;
        pass ``show_col_dendrogram=True`` to add a column dendrogram.

        Cell-level maps (``aggregate=False``) subsample to ``max_rows`` rows by default
        (stratified by group strip when enabled). Row labels default off for
        cell-level plots; pass ``show_row_labels=True`` to show cell IDs.
        """
        features = list(features)
        scaled = self.scaled_matrix
        missing = [f for f in features if f not in scaled.columns]
        if missing:
            raise ValueError(
                f"{len(missing)} features not in scaled_matrix; e.g. {missing[:3]}. "
                "Make sure features come from de_table (same float column type)."
            )
        sub = scaled[features]

        if aggregate:
            groups = self.cell_groups(sub)
            sub = summarize_groups(sub, groups, agg=aggregate_method)

        row_colors = None
        if not aggregate and cell_group_strip:
            row_colors = self.cell_groups(matrix=sub)

        if show_row_dendrogram is None:
            show_row_dendrogram = not aggregate
        if show_col_dendrogram is None:
            show_col_dendrogram = not aggregate

        if show_row_labels is None:
            show_row_labels = aggregate

        return plot_heatmap(
            sub,
            cluster_rows=cluster_rows,
            cluster_cols=cluster_cols,
            show_row_dendrogram=show_row_dendrogram,
            show_col_dendrogram=show_col_dendrogram,
            row_colors=row_colors,
            method=method,
            metric=metric,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            show_row_labels=show_row_labels,
            show_col_labels=show_col_labels,
            title=title,
            figsize=figsize,
            save=self._normalize_figure_save_path(save),
            dpi=dpi,
            save_pad_inches=save_pad_inches,
            max_rows=max_rows,
            random_state=random_state,
        )

    def boxplot(
        self,
        features: Iterable,
        *,
        log10: bool = True,
        test: str = "wilcoxon",
        group_order: Sequence[str] | None = None,
        ncols: int = 3,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        save: str | Path | None = None,
        dpi: int = 300,
    ):
        """Box-plot panel for the requested features (uses the *normalized* matrix)."""
        matrix = self.norm_matrix
        groups = self.cell_groups(matrix)
        return plot_boxplot(
            matrix=matrix,
            cell_groups=groups,
            features=features,
            group_order=group_order,
            test=test,
            log10=log10,
            ncols=ncols,
            figsize=figsize,
            title=title,
            save=self._normalize_figure_save_path(save),
            dpi=dpi,
        )
