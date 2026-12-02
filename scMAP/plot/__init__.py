"""Downstream metabolomics plots (delegate to scMAP_plot, MetaboAnalyst-aligned)."""

from .io import (
    MetaboData,
    infer_norm_tag_from_path,
    list_per_file_norm_names,
    load_global_metabolites,
    load_merged_norm,
    load_merged_scaled,
    load_per_file_norm,
    load_per_file_norm_dir,
    load_selected_per_file_norm,
    resolve_norm_dir,
)
from .stats import differential_test, log_transform, summarize_groups
from .volcano import plot_volcano
from .heatmap import plot_heatmap
from .boxplot import (
    plot_boxplot,
    plot_feature_boxplot_by_files,
    plot_feature_boxplot_from_dir,
    plot_feature_boxplots_from_dir,
)
from .commonality_workflow import prepare_commonality_inputs, run_commonality_workflow
from .plotter import MetaboPlotter
from .commonality import (
    build_file_feature_matrices,
    compute_commonality,
    rank_common_features,
    plot_commonality_volcano,
    plot_prevalence_scatter,
    plot_commonality_heatmap,
    plot_commonality_boxplot,
)

__all__ = [
    "MetaboData",
    "MetaboPlotter",
    "infer_norm_tag_from_path",
    "resolve_norm_dir",
    "list_per_file_norm_names",
    "load_global_metabolites",
    "load_merged_norm",
    "load_merged_scaled",
    "load_per_file_norm",
    "load_per_file_norm_dir",
    "load_selected_per_file_norm",
    "prepare_commonality_inputs",
    "run_commonality_workflow",
    "log_transform",
    "differential_test",
    "summarize_groups",
    "plot_volcano",
    "plot_heatmap",
    "plot_boxplot",
    "plot_feature_boxplot_by_files",
    "plot_feature_boxplot_from_dir",
    "plot_feature_boxplots_from_dir",
    "build_file_feature_matrices",
    "compute_commonality",
    "rank_common_features",
    "plot_commonality_volcano",
    "plot_prevalence_scatter",
    "plot_commonality_heatmap",
    "plot_commonality_boxplot",
]
