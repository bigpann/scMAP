from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd


def _append_mz(ref_mz: np.ndarray, mz: float) -> np.ndarray:
    if not np.any(np.isclose(ref_mz, float(mz), rtol=0.0, atol=1e-9)):
        return np.sort(np.append(ref_mz, float(mz)))
    return ref_mz


def load_reference_mz(
    reference_csv: str | Path,
    anchor_mz: float,
    extra_mz: float | Sequence[float] | None = None,
    column_name: str = "Theoretical mass, m/z",
) -> np.ndarray:
    """Load reference m/z values and ensure requested peaks are present.

    ``anchor_mz`` is kept so ``gen_cell_metabolites`` can find cells.
    ``extra_mz`` adds other peaks that must exist in the consensus space
    (for example the substance used for specified-mz normalization).
    """
    ref_df = pd.read_csv(reference_csv)
    if column_name in ref_df.columns:
        ref_mz = pd.to_numeric(ref_df[column_name], errors="coerce").dropna().to_numpy(dtype=float)
    else:
        ref_mz = pd.to_numeric(ref_df.iloc[:, 3], errors="coerce").dropna().to_numpy(dtype=float)

    ref_mz = np.unique(np.sort(ref_mz))
    ref_mz = _append_mz(ref_mz, anchor_mz)
    extras: list[float] = []
    if extra_mz is not None:
        if isinstance(extra_mz, (int, float, np.floating)):
            extras = [float(extra_mz)]
        else:
            extras = [float(x) for x in extra_mz]
    for mz in extras:
        ref_mz = _append_mz(ref_mz, mz)
    return np.unique(np.sort(ref_mz))


def resolve_mz_column(columns, mz: float, *, tol: float = 1e-4) -> float:
    """Return the nearest column label to ``mz`` within ``tol``."""
    values = np.asarray(list(columns), dtype=float)
    if values.size == 0:
        raise ValueError("matrix has no m/z columns")
    idx = int(np.argmin(np.abs(values - float(mz))))
    matched = float(values[idx])
    if abs(matched - float(mz)) > float(tol):
        raise ValueError(
            f"No m/z column within tol={tol} for {mz}; nearest is {matched}"
        )
    return matched


def normalize_aligned_mat_by_feature(
    aligned_mat: pd.DataFrame,
    source_mat: pd.DataFrame,
    feature_mz: float,
    *,
    tol: float = 1e-4,
) -> pd.DataFrame:
    """Divide each cell row by the intensity of ``feature_mz`` in ``source_mat``."""
    if aligned_mat.empty:
        return aligned_mat.copy()
    if source_mat.empty:
        out = aligned_mat.copy().astype(float)
        out.loc[:, :] = np.nan
        return out

    col = resolve_mz_column(source_mat.columns, feature_mz, tol=tol)
    denom = source_mat.reindex(index=aligned_mat.index)[col].astype(float)
    denom = denom.where(np.isfinite(denom) & (denom > 0), np.nan)
    out = aligned_mat.astype(float).div(denom, axis=0)
    out.columns = aligned_mat.columns.copy()
    out.columns.name = aligned_mat.columns.name
    out.index = aligned_mat.index.copy()
    return out


def normalize_aligned_mat_by_geomean(
    aligned_mat: pd.DataFrame,
    source_mat: pd.DataFrame,
    feature_mz: Sequence[float],
    *,
    tol: float = 1e-4,
    min_valid: int = 1,
) -> pd.DataFrame:
    """Divide each cell by the geometric mean of a given lipid set.

    For each cell, intensities of ``feature_mz`` are taken from ``source_mat``.
    Only strictly positive finite values enter the geometric mean; if fewer than
    ``min_valid`` lipids are detected, that cell's denominator is missing.
    """
    if aligned_mat.empty:
        return aligned_mat.copy()
    mz_list = [float(x) for x in feature_mz]
    if not mz_list:
        raise ValueError("feature_mz for geometric-mean normalization must be a non-empty list")
    if source_mat.empty:
        out = aligned_mat.copy().astype(float)
        out.loc[:, :] = np.nan
        return out

    matched_cols = [resolve_mz_column(source_mat.columns, mz, tol=tol) for mz in mz_list]
    panel = source_mat.reindex(index=aligned_mat.index)[matched_cols].astype(float)
    values = panel.to_numpy(dtype=float, copy=True)
    valid = np.isfinite(values) & (values > 0)
    n_valid = valid.sum(axis=1)
    logs = np.full_like(values, np.nan, dtype=float)
    logs[valid] = np.log(values[valid])
    mean_log = np.full(n_valid.shape, np.nan, dtype=float)
    has_any = n_valid > 0
    if np.any(has_any):
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_log[has_any] = np.nanmean(logs[has_any], axis=1)
    denom = np.exp(mean_log)
    denom = np.where(n_valid >= int(min_valid), denom, np.nan)
    denom_s = pd.Series(denom, index=aligned_mat.index)
    out = aligned_mat.astype(float).div(denom_s, axis=0)
    out.columns = aligned_mat.columns.copy()
    out.columns.name = aligned_mat.columns.name
    out.index = aligned_mat.index.copy()
    return out


def build_consensus_from_reference(
    raw_df: pd.DataFrame,
    global_mz: np.ndarray,
    tol_da: float,
    ppm: float,
) -> tuple[pd.DataFrame, np.ndarray]:
    work = raw_df[["Mass", "Intensity"]].copy()
    work["Mass"] = work["Mass"].astype(float)
    work["Intensity"] = work["Intensity"].astype(float)

    observed = work["Mass"].to_numpy(dtype=float)
    intensities = work["Intensity"].to_numpy(dtype=float)
    scans = work.index.to_numpy()

    if observed.size == 0 or global_mz.size == 0:
        empty = pd.DataFrame(
            columns=["ConsensusID", "ConsensusMz", "ObservedMass", "Intensity", "DeltaDa", "DeltaPPM", "Occurrence"]
        )
        return empty, global_mz

    pos = np.searchsorted(global_mz, observed, side="left")
    left = np.clip(pos - 1, 0, global_mz.size - 1)
    right = np.clip(pos, 0, global_mz.size - 1)
    left_diff = np.abs(observed - global_mz[left])
    right_diff = np.abs(observed - global_mz[right])
    use_right = right_diff < left_diff

    idx = np.where(use_right, right, left)
    assigned_mz = global_mz[idx]
    delta_da = observed - assigned_mz
    tol = np.maximum(float(tol_da), assigned_mz * float(ppm) * 1e-6)
    accept = np.abs(delta_da) <= tol

    if not np.any(accept):
        empty = pd.DataFrame(
            columns=["ConsensusID", "ConsensusMz", "ObservedMass", "Intensity", "DeltaDa", "DeltaPPM", "Occurrence"]
        )
        return empty, global_mz

    accepted_mz = assigned_mz[accept]
    accepted_obs = observed[accept]
    accepted_int = intensities[accept]
    accepted_scan = scans[accept]
    accepted_delta_da = delta_da[accept]
    accepted_delta_ppm = (
        np.divide(
            accepted_delta_da,
            accepted_mz,
            out=np.zeros_like(accepted_delta_da, dtype=float),
            where=accepted_mz != 0,
        )
        * 1e6
    )

    occ_map = pd.Series(accepted_mz).value_counts(sort=False)
    consensus_id_lookup = {mz: f"STD_{i + 1:06d}" for i, mz in enumerate(global_mz)}

    consensus = pd.DataFrame(
        {
            "Scan": accepted_scan,
            "ConsensusID": [consensus_id_lookup[mz] for mz in accepted_mz],
            "ConsensusMz": accepted_mz,
            "ObservedMass": accepted_obs,
            "Intensity": accepted_int,
            "DeltaDa": accepted_delta_da,
            "DeltaPPM": accepted_delta_ppm,
            "Occurrence": [int(occ_map.get(mz, 0)) for mz in accepted_mz],
        }
    ).set_index("Scan")
    consensus = consensus.sort_index(kind="mergesort")
    return consensus, global_mz


def apply_global_vote_filter(
    ms: Any,
    ref_mz: np.ndarray,
    min_files_x: int,
    min_ratio_y: float,
    normalize_fn: Any,
    norm_mz: float,
    norm_mz_tol: float = 1e-4,
    gmean_mz: Sequence[float] | None = None,
    gmean_min_valid: int = 1,
    min_detected_per_cell: int = 0,
) -> np.ndarray:
    """Build aligned matrix in global reference space and keep voted metabolites.

    After voting, keep cells with at least min_detected_per_cell positive
    retained peaks before normalizing. A threshold of zero keeps all cells.
    Three normalization tracks are written per file:
    - ``*_tic``: divide by ``NormalizationTIC``
    - ``*_anchor``: divide by the per-cell intensity of ``norm_mz``
    - ``*_gmean``: divide by the geometric mean of ``gmean_mz``
    """
    global_all_mz = ref_mz.copy()
    matched_norm_mz = resolve_mz_column(global_all_mz, norm_mz, tol=norm_mz_tol)
    print(f"Specified-substance normalization uses m/z {matched_norm_mz}")
    gmean_list = [] if gmean_mz is None else [float(x) for x in gmean_mz]
    if not gmean_list:
        raise ValueError("gmean_mz must be a non-empty list of lipid m/z for geometric-mean normalization")
    matched_gmean_mz = [resolve_mz_column(global_all_mz, mz, tol=norm_mz_tol) for mz in gmean_list]
    print(f"Geometric-mean normalization uses m/z {matched_gmean_mz} (min_valid={int(gmean_min_valid)})")
    ratio_by_file: dict[str, pd.Series] = {}
    detail_frames: list[pd.DataFrame] = []

    for file_name, ms_data in ms.data.items():
        aligned = ms_data.metabolite_mat.copy()
        aligned.columns = aligned.columns.astype(float)
        aligned = aligned.reindex(columns=global_all_mz)
        aligned.columns.name = "GlobalMz"
        ms_data.aligned_metabolite_mat = aligned

        n_cells = int(aligned.shape[0])
        if n_cells > 0:
            ratio_series = (aligned.gt(0).sum(axis=0) / float(n_cells)).astype(float)
        else:
            ratio_series = pd.Series(0.0, index=aligned.columns, dtype=float)
        ratio_by_file[file_name] = ratio_series.reindex(global_all_mz).fillna(0.0)

    ratio_df = pd.DataFrame(ratio_by_file, index=global_all_mz)
    pass_file_count = (ratio_df >= float(min_ratio_y)).sum(axis=1)
    kept_mz = np.sort(ratio_df.index[pass_file_count >= int(min_files_x)].to_numpy(dtype=float))

    for file_name, ms_data in ms.data.items():
        full_aligned = ms_data.aligned_metabolite_mat
        aligned = full_aligned.reindex(columns=kept_mz)
        if min_detected_per_cell > 0:
            detected = aligned.gt(0).sum(axis=1)
            before = len(aligned)
            aligned = aligned.loc[detected >= min_detected_per_cell]
            print(f"{file_name}: kept {len(aligned)}/{before} cells "
                  f"(removed {before - len(aligned)} with < {min_detected_per_cell} detected peaks)")
        aligned.columns.name = "GlobalMz"
        ms_data.aligned_metabolite_mat = aligned

        ms_data.aligned_metabolite_mat_norm_tic = normalize_fn(
            aligned_mat=aligned,
            cell_events=ms_data.cell_events,
            denominator_column="NormalizationTIC",
        )
        ms_data.aligned_metabolite_mat_norm_anchor = normalize_aligned_mat_by_feature(
            aligned_mat=aligned,
            source_mat=full_aligned,
            feature_mz=matched_norm_mz,
            tol=norm_mz_tol,
        )
        ms_data.aligned_metabolite_mat_norm_gmean = normalize_aligned_mat_by_geomean(
            aligned_mat=aligned,
            source_mat=full_aligned,
            feature_mz=matched_gmean_mz,
            tol=norm_mz_tol,
            min_valid=gmean_min_valid,
        )

        screen = ms_data.metabolite_screen.copy()
        if not screen.empty:
            screen["GlobalVoteKeep"] = screen["ConsensusMz"].isin(kept_mz)
            screen["Keep"] = screen["GlobalVoteKeep"].astype(bool)
            ms_data.metabolite_screen = screen

        if kept_mz.size > 0:
            map_df = pd.DataFrame(
                {
                    "File": file_name,
                    "LocalMetaboliteID": [f"STD_{i + 1:06d}" for i in range(kept_mz.size)],
                    "LocalMz": kept_mz,
                    "Assigned": True,
                    "GlobalMetaboliteID": [f"GLB_{i + 1:06d}" for i in range(kept_mz.size)],
                    "GlobalMz": kept_mz,
                    "DeltaDa": 0.0,
                    "DeltaPPM": 0.0,
                }
            )
        else:
            map_df = pd.DataFrame(
                columns=[
                    "File",
                    "LocalMetaboliteID",
                    "LocalMz",
                    "Assigned",
                    "GlobalMetaboliteID",
                    "GlobalMz",
                    "DeltaDa",
                    "DeltaPPM",
                ]
            )
        ms_data.aligned_metabolite_map = map_df
        detail_frames.append(map_df)

    file_occ = (
        (ratio_df.reindex(kept_mz) >= float(min_ratio_y)).sum(axis=1).to_numpy(dtype=int)
        if kept_mz.size > 0
        else np.array([], dtype=int)
    )
    ms.global_metabolites = pd.DataFrame(
        {
            "GlobalMetaboliteID": [f"GLB_{i + 1:06d}" for i in range(kept_mz.size)],
            "GlobalMz": kept_mz,
            "FileOccurrence": file_occ,
        }
    )
    ms.global_alignment_detail = (
        pd.concat([d for d in detail_frames if not d.empty], ignore_index=True)
        if detail_frames
        else pd.DataFrame(
            columns=[
                "File",
                "LocalMetaboliteID",
                "LocalMz",
                "Assigned",
                "GlobalMetaboliteID",
                "GlobalMz",
                "DeltaDa",
                "DeltaPPM",
            ]
        )
    )
    return kept_mz


def run_umap_grid(
    ms: Any,
    reductions: Iterable[str],
    embedding_sources: Iterable[str],
    n_components: int = 2,
    n_neighbors: int = 10,
    min_dist: float = 0.03,
    random_state: int = 0,
) -> None:
    for reduction in reductions:
        for embedding_source in embedding_sources:
            ms.run_umap(
                reduction=reduction,
                embedding_source=embedding_source,
                n_components=n_components,
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                random_state=random_state,
            )


def run_cluster_grid(ms: Any, reductions: Iterable[str], cluster_settings: Iterable[tuple[str, int, float, float]]) -> None:
    for reduction in reductions:
        for embedding_source, n_neighbors, prune_snn, resolution in cluster_settings:
            ms.find_neighbors(
                reduction=reduction,
                embedding_source=embedding_source,
                n_neighbors=n_neighbors,
                graph_method="snn",
                prune_snn=prune_snn,
            )
            ms.find_clusters(
                reduction=reduction,
                embedding_source=embedding_source,
                resolution=resolution,
            )


def export_marker_umap_jobs(
    ms: Any,
    output_dir: Path,
    n_markers_per_cluster: int = 3,
    point_size: float = 10.0,
) -> None:
    plot_markers_root = output_dir / "plots" / "markers"
    plot_markers_root.mkdir(parents=True, exist_ok=True)
    marker_jobs = [
        (reduction, emb)
        for reduction in ("pca_merged_tic", "pca_merged_anchor", "pca_merged_gmean")
        for emb in ("norm_matrix", "scaled_matrix", "pca", "harmony")
    ]
    for reduction, embedding_source in marker_jobs:
        cc = ms.cluster_column_for_embedding(reduction, embedding_source)
        if cc not in ms.obs.columns:
            continue
        ms.export_marker_umap_bundle(
            reduction=reduction,
            embedding_source=embedding_source,
            output_roots=[plot_markers_root],
            n_markers_per_cluster=n_markers_per_cluster,
            marker_layer="norm",
            test="wilcoxon",
            log_color=True,
            point_size=point_size,
        )


def _available_umap_specs(ms: Any):
    for mode in ("tic", "anchor", "gmean"):
        for source, suffix, tag in (
            ("norm_matrix", "_norm", "norm"),
            ("scaled_matrix", "_metabolites", "scaled"),
            ("pca", "", "pca"),
            ("harmony", "_harmony", "harmony"),
        ):
            data_type = f"umap_{mode}{suffix}"
            files = [name for name, data in ms.data.items()
                     if not getattr(data, data_type, pd.DataFrame()).empty]
            if files:
                yield data_type, f"{mode}_{tag}", mode, source, files


def save_core_outputs(ms: Any, output_dir: Path) -> None:
    """Export available results, including only UMAP routes that were computed."""
    ms.save(data_type="aligned_metabolite_mat", path=output_dir / "aligned_mat")
    ms.save_global(data_type="global_metabolites", path=output_dir / "global")
    for mode in ("tic", "anchor", "gmean"):
        pca_type = f"pca_merged_{mode}"
        pca = getattr(ms, pca_type, None)
        if pca is not None and not pca.is_empty():
            ms.save_merged_pca(data_type=pca_type, path=output_dir / "pca_merged")
        harmony_type = f"harmony_embeddings_{mode}"
        if not getattr(ms, harmony_type, pd.DataFrame()).empty:
            ms.save_harmony_embeddings(data_type=harmony_type, path=output_dir / "pca_merged")
    for data_type, _, _, _, files in _available_umap_specs(ms):
        for name in files:
            ms.save(data_type=data_type, path=output_dir / "umap", file_name=name)



def save_reference_alignment_tables(
    ms: Any,
    ref_mz: np.ndarray,
    output_dir: Path,
    tol_da: float,
    ppm: float,
) -> None:
    """
    Save both directions of alignment report:
    1) forward: reference list metabolite -> whether matched in each file
    2) reverse: file-local metabolite -> mapped reference metabolite and mass errors
    """
    report_dir = output_dir / "alignment_to_reference"
    report_dir.mkdir(parents=True, exist_ok=True)

    ref_unique = np.unique(np.sort(np.asarray(ref_mz, dtype=float)))
    ref_table = pd.DataFrame({"ReferenceMz": ref_unique})
    all_forward: list[pd.DataFrame] = []
    all_reverse: list[pd.DataFrame] = []

    def _nearest_reference(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if ref_unique.size == 0 or values.size == 0:
            return np.array([], dtype=float), np.array([], dtype=float)
        pos = np.searchsorted(ref_unique, values, side="left")
        left = np.clip(pos - 1, 0, ref_unique.size - 1)
        right = np.clip(pos, 0, ref_unique.size - 1)
        left_diff = np.abs(values - ref_unique[left])
        right_diff = np.abs(values - ref_unique[right])
        use_right = right_diff < left_diff
        idx = np.where(use_right, right, left)
        nearest = ref_unique[idx]
        delta = values - nearest
        return nearest, delta

    for file_name, ms_data in ms.data.items():
        consensus = ms_data.consensus.copy()
        screen = ms_data.metabolite_screen.copy()

        if consensus.empty:
            grouped = pd.DataFrame(
                columns=[
                    "ReferenceMz",
                    "MatchCount",
                    "ObservedMzMean",
                    "AbsDeltaDaMean",
                    "AbsDeltaDaMedian",
                    "AbsDeltaPPMMean",
                    "AbsDeltaPPMMedian",
                ]
            )
        else:
            use_cols = [c for c in ["ConsensusMz", "ObservedMass", "DeltaDa", "DeltaPPM"] if c in consensus.columns]
            grouped = (
                consensus[use_cols]
                .groupby("ConsensusMz", as_index=False)
                .agg(
                    MatchCount=("ObservedMass", "size"),
                    ObservedMzMean=("ObservedMass", "mean"),
                    AbsDeltaDaMean=("DeltaDa", lambda s: s.abs().mean()),
                    AbsDeltaDaMedian=("DeltaDa", lambda s: s.abs().median()),
                    AbsDeltaPPMMean=("DeltaPPM", lambda s: s.abs().mean()),
                    AbsDeltaPPMMedian=("DeltaPPM", lambda s: s.abs().median()),
                )
                .rename(columns={"ConsensusMz": "ReferenceMz"})
            )

        local_ids_by_ref = pd.DataFrame(columns=["ReferenceMz", "LocalMetaboliteIDs"])
        if (not screen.empty) and {"ConsensusID", "ConsensusMz"}.issubset(screen.columns):
            local_ids_by_ref = (
                screen.assign(ConsensusMz=pd.to_numeric(screen["ConsensusMz"], errors="coerce"))
                .dropna(subset=["ConsensusMz"])
                .groupby("ConsensusMz", as_index=False)["ConsensusID"]
                .agg(lambda s: ";".join(sorted({str(v) for v in s if pd.notna(v)})))
                .rename(columns={"ConsensusMz": "ReferenceMz", "ConsensusID": "LocalMetaboliteIDs"})
            )

        forward = (
            ref_table.merge(grouped, on="ReferenceMz", how="left")
            .merge(local_ids_by_ref, on="ReferenceMz", how="left")
            .sort_values("ReferenceMz", kind="mergesort")
            .reset_index(drop=True)
        )
        forward.insert(0, "File", file_name)
        forward["Found"] = forward["MatchCount"].fillna(0).astype(int) > 0
        forward["MatchedReferenceMz"] = np.where(forward["Found"], forward["ReferenceMz"], np.nan)
        forward = forward[
            [
                "File",
                "ReferenceMz",
                "Found",
                "MatchedReferenceMz",
                "LocalMetaboliteIDs",
                "MatchCount",
                "ObservedMzMean",
                "AbsDeltaDaMean",
                "AbsDeltaDaMedian",
                "AbsDeltaPPMMean",
                "AbsDeltaPPMMedian",
            ]
        ]
        forward.to_csv(report_dir / f"{file_name}_forward_list_to_file.csv", index=False)
        all_forward.append(forward)

        if (not screen.empty) and {"ConsensusID", "ConsensusMz"}.issubset(screen.columns):
            reverse = screen.copy()
            reverse["LocalMetaboliteID"] = reverse["ConsensusID"].astype(str)
            reverse["LocalMz"] = pd.to_numeric(reverse["ConsensusMz"], errors="coerce")
            reverse = reverse.dropna(subset=["LocalMz"]).copy()
            if "Keep" in reverse.columns:
                reverse["Keep"] = reverse["Keep"].fillna(False).astype(bool)
        else:
            reverse = pd.DataFrame(columns=["LocalMetaboliteID", "LocalMz", "Keep"])

        reverse = reverse[["LocalMetaboliteID", "LocalMz"] + ([ "Keep"] if "Keep" in reverse.columns else [])].copy()
        reverse = reverse.drop_duplicates(subset=["LocalMetaboliteID", "LocalMz"]).reset_index(drop=True)

        if reverse.empty:
            reverse["MatchedReferenceMz"] = np.nan
            reverse["Assigned"] = False
            reverse["DeltaDaToReference"] = np.nan
            reverse["DeltaPPMToReference"] = np.nan
            reverse["AbsDeltaDaMean"] = np.nan
            reverse["AbsDeltaDaMedian"] = np.nan
            reverse["AbsDeltaPPMMean"] = np.nan
            reverse["AbsDeltaPPMMedian"] = np.nan
        else:
            nearest_ref, delta_da = _nearest_reference(reverse["LocalMz"].to_numpy(dtype=float))
            tol_arr = np.maximum(float(tol_da), nearest_ref * float(ppm) * 1e-6)
            assigned = np.abs(delta_da) <= tol_arr
            delta_ppm = np.divide(
                delta_da,
                nearest_ref,
                out=np.zeros_like(delta_da, dtype=float),
                where=nearest_ref != 0,
            ) * 1e6

            reverse["MatchedReferenceMz"] = np.where(assigned, nearest_ref, np.nan)
            reverse["Assigned"] = assigned
            reverse["DeltaDaToReference"] = np.where(assigned, delta_da, np.nan)
            reverse["DeltaPPMToReference"] = np.where(assigned, delta_ppm, np.nan)

            error_stats = grouped.rename(columns={"ReferenceMz": "MatchedReferenceMz"})
            reverse = reverse.merge(
                error_stats[
                    [
                        "MatchedReferenceMz",
                        "AbsDeltaDaMean",
                        "AbsDeltaDaMedian",
                        "AbsDeltaPPMMean",
                        "AbsDeltaPPMMedian",
                    ]
                ],
                on="MatchedReferenceMz",
                how="left",
            )

        reverse.insert(0, "File", file_name)
        reverse.to_csv(report_dir / f"{file_name}_reverse_file_to_list.csv", index=False)
        all_reverse.append(reverse)

    if all_forward:
        pd.concat(all_forward, ignore_index=True).to_csv(report_dir / "all_files_forward_list_to_file.csv", index=False)
    if all_reverse:
        pd.concat(all_reverse, ignore_index=True).to_csv(report_dir / "all_files_reverse_file_to_list.csv", index=False)


def save_projection_plots(
    ms: Any,
    output_dir: Path,
    point_size: float = 10.0,
) -> None:
    """Plot available PCA/UMAP results; skip routes that were not computed."""
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    for mode in ("tic", "anchor", "gmean"):
        data_type = f"pca_merged_{mode}"
        pca = getattr(ms, data_type, None)
        if pca is None or pca.is_empty():
            continue
        for components in ((1, 2), (1, 3)):
            if pca.cell_embeddings.shape[1] < max(components):
                continue
            ms.save_pca_plot(
                data_type=data_type, components=components, color_by="file",
                path=plots_dir / f"pca_{mode}_PC1_PC{components[1]}.png",
                figsize=(8, 8), point_size=point_size, alpha=0.7,
            )
    for data_type, tag, mode, source, _ in _available_umap_specs(ms):
        cluster_col = ms.cluster_column_for_embedding(f"pca_merged_{mode}", source)
        colors = ["file"]
        if cluster_col in ms.obs.columns:
            colors.append("cluster")
        for color in colors:
            ms.save_umap_plot(
                data_type=data_type, color_by=color,
                path=plots_dir / f"{tag}_by_{color}.png",
                figsize=(8, 8), point_size=point_size, alpha=0.7,
            )
