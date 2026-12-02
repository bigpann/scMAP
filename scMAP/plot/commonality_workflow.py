"""End-to-end commonality analysis workflow for scMAP_test outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .commonality import (
    build_file_feature_matrices,
    compute_commonality,
    plot_commonality_boxplot,
    plot_commonality_heatmap,
    plot_commonality_volcano,
    plot_prevalence_scatter,
    rank_common_features,
)
from .io import infer_norm_tag_from_path, load_per_file_norm_dir, resolve_norm_dir

__all__ = [
    "prepare_commonality_inputs",
    "run_commonality_workflow",
]


def prepare_commonality_inputs(
    norm_dir: str | Path,
    *,
    target_files: Sequence[str],
    background_files: Sequence[str] | None = None,
    detection_threshold: float = 0.0,
    intensity_agg: str = "median",
    norm: str | None = None,
) -> dict:
    """Load per-file norm matrices and build prevalence / intensity summaries.

    ``norm_dir`` may be scMAP_test ``output_dir`` (pass ``norm='tic'|'anchor'|'gmean'``)
    or the ``normalized_only/tic|anchor|gmean`` folder itself.
    """
    norm_dir = resolve_norm_dir(norm_dir, norm=norm)
    norm_tag = infer_norm_tag_from_path(norm_dir)
    per_file_norm = load_per_file_norm_dir(norm_dir, norm=norm_tag)

    prevalence_matrix, intensity_matrix = build_file_feature_matrices(
        per_file_norm=per_file_norm,
        detection_threshold=detection_threshold,
        intensity_agg=intensity_agg,
    )

    if background_files is None:
        background_files_resolved = [
            f for f in prevalence_matrix.index if f not in set(target_files)
        ]
    else:
        background_files_resolved = [
            f for f in prevalence_matrix.index if f in set(background_files)
        ]

    if not background_files_resolved:
        raise ValueError("No background files available; check target/background settings.")

    file_to_set = {
        **{f: "target" for f in target_files},
        **{f: "background" for f in background_files_resolved},
    }

    return {
        "norm_dir": norm_dir,
        "norm_tag": norm_tag,
        "per_file_norm": per_file_norm,
        "prevalence_matrix": prevalence_matrix,
        "intensity_matrix": intensity_matrix,
        "background_files_resolved": background_files_resolved,
        "file_to_set": file_to_set,
    }


def run_commonality_workflow(
    norm_dir: str | Path,
    *,
    target_files: Sequence[str],
    background_files: Sequence[str] | None = None,
    downstream_dir: str | Path,
    norm: str | None = None,
    detection_threshold: float = 0.0,
    intensity_agg: str = "median",
    min_prevalence_in: float = 0.2,
    min_prevalence_gap: float = 0.01,
    min_log2fc_intensity: float = 0.2,
    max_pvalue: float = 0.30,
    min_target_files_pass: int | None = None,
    min_target_files_pass_intensity: int | None = None,
    test: str = "wilcoxon",
    top_n_rank: int = 30,
    top_n_heatmap: int = 20,
    top_n_boxplot: int = 12,
    save_tables: bool = True,
    save_plots: bool = True,
) -> dict:
    """Run commonality statistics, export tables, and optionally draw summary plots."""
    norm_dir = Path(norm_dir)
    downstream_dir = Path(downstream_dir)
    downstream_dir.mkdir(parents=True, exist_ok=True)

    if min_target_files_pass is None:
        min_target_files_pass = len(target_files)
    if min_target_files_pass_intensity is None:
        min_target_files_pass_intensity = len(target_files)

    prepared = prepare_commonality_inputs(
        norm_dir,
        target_files=target_files,
        background_files=background_files,
        detection_threshold=detection_threshold,
        intensity_agg=intensity_agg,
        norm=norm,
    )
    norm_tag = prepared["norm_tag"]
    prevalence_matrix = prepared["prevalence_matrix"]
    intensity_matrix = prepared["intensity_matrix"]
    background_files_resolved = prepared["background_files_resolved"]
    file_to_set = prepared["file_to_set"]

    commonality_table = compute_commonality(
        prevalence_matrix=prevalence_matrix,
        intensity_matrix=intensity_matrix,
        target_files=target_files,
        background_files=background_files,
        min_prevalence_in=min_prevalence_in,
        min_prevalence_gap=min_prevalence_gap,
        min_log2fc_intensity=min_log2fc_intensity,
        max_pvalue=max_pvalue,
        min_target_files_pass=min_target_files_pass,
        min_target_files_pass_intensity=min_target_files_pass_intensity,
        test=test,
    )
    top_common = rank_common_features(commonality_table, top_n=top_n_rank)

    plot_dir = downstream_dir / f"commonality_plots_{norm_tag}"
    if save_plots:
        plot_dir.mkdir(parents=True, exist_ok=True)

    if save_tables:
        commonality_csv = downstream_dir / f"commonality_table_{norm_tag}.csv"
        top_common_csv = downstream_dir / f"commonality_top_{norm_tag}.csv"
        commonality_table.to_csv(commonality_csv, index=False)
        top_common.to_csv(top_common_csv, index=False)
    else:
        commonality_csv = None
        top_common_csv = None

    if save_plots:
        plot_commonality_volcano(
            commonality_table,
            title=f"Commonality Volcano ({norm_tag})",
            save=plot_dir / "commonality_volcano.svg",
        )
        plot_prevalence_scatter(
            commonality_table,
            title=f"Prevalence In vs Out ({norm_tag})",
            save=plot_dir / "prevalence_scatter.svg",
        )
        top_features = top_common["feature"].tolist()[:top_n_heatmap]
        if top_features:
            plot_commonality_heatmap(
                intensity_matrix,
                top_features=top_features,
                file_to_set=file_to_set,
                cmap="viridis",
                title=f"Top Common Intensity Heatmap ({norm_tag})",
                save=plot_dir / "top_common_intensity_heatmap.svg",
            )
            plot_commonality_boxplot(
                intensity_matrix,
                top_features=top_features[:top_n_boxplot],
                target_files=target_files,
                background_files=background_files_resolved,
                ncols=3,
                save=plot_dir / "top_common_boxplot.svg",
            )

    return {
        **prepared,
        "commonality_table": commonality_table,
        "top_common": top_common,
        "downstream_dir": downstream_dir,
        "plot_dir": plot_dir if save_plots else None,
        "commonality_csv": commonality_csv,
        "top_common_csv": top_common_csv,
    }
