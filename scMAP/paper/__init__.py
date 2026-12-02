"""Figures used by the paper notebooks."""

from .dose import plot_stim_dose_boxplots
from .heatmap import plot_grouped_cell_heatmap
from .pie import plot_pc_pe_composition_pies
from .umap import plot_group_cluster_bars, plot_norm_umap

__all__ = [
    "plot_grouped_cell_heatmap",
    "plot_group_cluster_bars",
    "plot_pc_pe_composition_pies",
    "plot_norm_umap",
    "plot_stim_dose_boxplots",
]
