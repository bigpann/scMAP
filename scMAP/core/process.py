from __future__ import annotations

import logging
import os
import json
import time
import re
from pathlib import Path

import numpy as np
import pandas as pd

from scMAP.file import PCAResult, SCData, load_data
from scMAP.plot.stats import differential_test
from scMAP.method import (
    apply_min_ratio_filter,
    apply_pca_loading_filter,
    build_cell_metabolite_screen,
    build_cell_metabolite_tables,
    build_consensus,
    build_knn_graph,
    build_global_metabolite_alignment,
    build_min_ratio_curve,
    build_pca_loading_curve,
    build_pca_selection_table,
    build_ratio_selection_table,
    consensus_to_mat,
    louvain_clusters,
    run_harmony_embeddings,
    run_pca as run_pca_matrix,
    scale_matrix,
    save_embedding_plot,
    save_min_ratio_curve_plot,
    save_pca_loading_curve_plot,
    save_umap_feature_plot,
)

logger = logging.getLogger(__name__)

# region agent log
_DEBUG_LOG_PATH = Path('debug-af127c.log')


def _debug_log(hypothesis_id: str, location: str, message: str, data: dict) -> None:
    payload = {
        'sessionId': 'af127c',
        'runId': 'pre-fix',
        'hypothesisId': hypothesis_id,
        'location': location,
        'message': message,
        'data': data,
        'timestamp': int(time.time() * 1000),
    }
    try:
        with _DEBUG_LOG_PATH.open('a', encoding='utf-8') as f:
            f.write(json.dumps(payload, ensure_ascii=True) + '\n')
    except Exception:
        pass


# endregion


_NORM_MODES: tuple[str, ...] = ('tic', 'anchor', 'gmean')


def _normalize_mode_name(mode: str) -> str:
    value = str(mode).strip().lower()
    mapping = {
        'tic': 'tic',
        'mode1': 'tic',
        'total_ion_current': 'tic',
        'anchor': 'anchor',
        'mode2': 'anchor',
        'anchor_intensity': 'anchor',
        'gmean': 'gmean',
        'geomean': 'gmean',
        'geometric_mean': 'gmean',
        'mode3': 'gmean',
    }
    if value not in mapping:
        raise ValueError(
            "normalization_modes only supports: 'tic', 'anchor', 'gmean' "
            "(also accepts 'mode1', 'mode2', 'mode3')"
        )
    return mapping[value]


def _pca_reductions() -> dict[str, str]:
    return {f'pca_merged_{mode}': mode for mode in _NORM_MODES}


def _require_reduction_mode(reduction: str) -> str:
    mapping = _pca_reductions()
    if reduction not in mapping:
        raise ValueError(f"reduction must be one of: {', '.join(sorted(mapping))}")
    return mapping[reduction]


def _umap_data_types() -> set[str]:
    out: set[str] = set()
    for mode in _NORM_MODES:
        out.update(
            {
                f'umap_{mode}',
                f'umap_{mode}_metabolites',
                f'umap_{mode}_norm',
                f'umap_{mode}_harmony',
            }
        )
    return out


def _cluster_col_for_umap(dt: str, obs: pd.DataFrame | None = None) -> str:
    rest = str(dt)
    if rest.startswith('umap_'):
        rest = rest[len('umap_'):]
    for mode in _NORM_MODES:
        if rest == mode:
            return f'cluster_pca_{mode}'
        if rest == f'{mode}_norm':
            return f'cluster_norm_{mode}'
        if rest == f'{mode}_harmony':
            return f'cluster_harmony_{mode}'
        if rest == f'{mode}_metabolites':
            feat_col = f'cluster_feature_selected_{mode}'
            if obs is not None and feat_col in obs.columns:
                return feat_col
            return f'cluster_metabolites_{mode}'
    return 'cluster'


def _parse_normalization_modes(normalization_modes) -> tuple[str, ...]:
    if normalization_modes is None:
        return tuple()
    if isinstance(normalization_modes, str):
        items = [normalization_modes]
    else:
        items = list(normalization_modes)
    if not items:
        return tuple()
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        mode = _normalize_mode_name(item)
        if mode not in seen:
            seen.add(mode)
            out.append(mode)
    return tuple(out)


def _normalize_aligned_mat_by_denominator(
    aligned_mat: pd.DataFrame,
    cell_events: pd.DataFrame,
    denominator_column: str,
) -> pd.DataFrame:
    if aligned_mat.empty:
        return aligned_mat.copy()
    if cell_events.empty or denominator_column not in cell_events.columns:
        out = aligned_mat.copy().astype(float)
        out.loc[:, :] = np.nan
        return out

    denom = cell_events.reindex(aligned_mat.index)[denominator_column].astype(float)
    denom = denom.where(np.isfinite(denom) & (denom > 0), np.nan)
    out = aligned_mat.astype(float).div(denom, axis=0)
    out.columns = aligned_mat.columns.copy()
    out.columns.name = aligned_mat.columns.name
    out.index = aligned_mat.index.copy()
    return out


class Process:
    """Single-cell MS workflow for consensus generation, cell screening, and cross-file metabolite alignment."""

    def __init__(self) -> None:
        self.data: dict[str, SCData] = {}
        self._dir: str | None = None
        self.global_metabolites: pd.DataFrame = pd.DataFrame()
        self.global_alignment_detail: pd.DataFrame = pd.DataFrame()
        self.ratio_curve: pd.DataFrame = pd.DataFrame()
        self.ratio_selection: pd.DataFrame = pd.DataFrame()
        self.pca_curve: pd.DataFrame = pd.DataFrame()
        self.pca_selection: pd.DataFrame = pd.DataFrame()
        # merged scaled matrices across files
        self.merged_scaled_tic: pd.DataFrame = pd.DataFrame()
        self.merged_scaled_anchor: pd.DataFrame = pd.DataFrame()
        self.merged_scaled_gmean: pd.DataFrame = pd.DataFrame()
        # merged normalized-only matrices (aligned + norm, no per-column scale)
        self.merged_norm_tic: pd.DataFrame = pd.DataFrame()
        self.merged_norm_anchor: pd.DataFrame = pd.DataFrame()
        self.merged_norm_gmean: pd.DataFrame = pd.DataFrame()
        # merged feature-selected matrices (column subset only, no zero-filled missing features)
        self.merged_feature_selected_tic: pd.DataFrame = pd.DataFrame()
        self.merged_feature_selected_anchor: pd.DataFrame = pd.DataFrame()
        self.merged_feature_selected_gmean: pd.DataFrame = pd.DataFrame()
        self.feature_selection_merged_tic: pd.DataFrame = pd.DataFrame()
        self.feature_selection_merged_anchor: pd.DataFrame = pd.DataFrame()
        self.feature_selection_merged_gmean: pd.DataFrame = pd.DataFrame()
        self.merged_cell_source: pd.DataFrame = pd.DataFrame()  # 记录每个cell来自哪个文件
        # merged PCA results
        self.pca_merged_tic: PCAResult = PCAResult()
        self.pca_merged_anchor: PCAResult = PCAResult()
        self.pca_merged_gmean: PCAResult = PCAResult()
        self.harmony_embeddings_tic: pd.DataFrame = pd.DataFrame()
        self.harmony_embeddings_anchor: pd.DataFrame = pd.DataFrame()
        self.harmony_embeddings_gmean: pd.DataFrame = pd.DataFrame()
        # merged cell-level metadata (MultiIndex: File, Cell)
        self.obs: pd.DataFrame = pd.DataFrame()
        # file-level annotations propagated into obs (e.g. tech_batch/tissue_group/bio_batch)
        self._file_obs_annotations: dict[str, dict[str, object]] = {}
        # cached neighbor graphs: key = f"{reduction}:{route}"
        self.neighbors: dict[str, object] = {}

    def _ensure_obs_index(self, index: pd.Index) -> pd.DataFrame:
        if not isinstance(index, pd.MultiIndex) or index.nlevels < 2:
            raise ValueError("Expected a MultiIndex (File, Cell) for merged results")
        if self.obs.empty or not self.obs.index.equals(index):
            obs = pd.DataFrame(index=index.copy())
            obs.index.names = list(index.names)
            obs["file"] = index.get_level_values(0).astype(str)
            self.obs = obs
        else:
            if "file" not in self.obs.columns:
                self.obs["file"] = index.get_level_values(0).astype(str)

        # Always (re)apply configured file-level annotations onto current obs index.
        if self._file_obs_annotations:
            file_values = self.obs["file"].astype(str)
            col_maps: dict[str, dict[str, object]] = {}
            for file_name, ann in self._file_obs_annotations.items():
                for col, value in ann.items():
                    if col not in col_maps:
                        col_maps[col] = {}
                    col_maps[col][str(file_name)] = value
            for col, mapping in col_maps.items():
                self.obs[col] = file_values.map(mapping)
        return self.obs

    def _select_feature_block(self, reduction: str, embedding_source: str) -> tuple[pd.DataFrame, str]:
        """Pick features for neighbors/clusters and return (features, route_key)."""
        mode = _require_reduction_mode(reduction)
        src_key = self._normalize_embedding_source_key(embedding_source)

        if src_key == "pca":
            pca_result = getattr(self, reduction)
            if pca_result.is_empty():
                raise ValueError(f"No merged PCA result for {reduction!r}; please run run_pca_merged() first")
            features = pca_result.cell_embeddings
            route = "pca"
        elif src_key == "scaled_matrix":
            merged_attr = f"merged_scaled_{mode}"
            merged = getattr(self, merged_attr)
            if merged.empty or merged.shape[0] == 0 or merged.shape[1] == 0:
                raise ValueError(
                    f"No merged matrix for {merged_attr!r}; please run merge_scaled_data() or scale_merged_norm() first"
                )
            features = merged.select_dtypes(include=[np.number])
            route = "metabolites"
        elif src_key == "norm_matrix":
            merged_attr = f"merged_norm_{mode}"
            merged = getattr(self, merged_attr)
            if merged.empty or merged.shape[0] == 0 or merged.shape[1] == 0:
                raise ValueError(
                    f"No merged matrix for {merged_attr!r}; please run merge_norm_data() for the matching mode first"
                )
            features = merged.select_dtypes(include=[np.number])
            route = "norm"
        elif src_key == "harmony":
            emb_attr = f"harmony_embeddings_{mode}"
            harmonized = getattr(self, emb_attr)
            if harmonized.empty or harmonized.shape[0] == 0 or harmonized.shape[1] == 0:
                raise ValueError(
                    f"No harmonized embeddings for {emb_attr!r}; please run run_harmony_merged() first"
                )
            features = harmonized.select_dtypes(include=[np.number])
            route = "harmony"
        else:
            merged_attr = f"merged_feature_selected_{mode}"
            merged = getattr(self, merged_attr)
            if merged.empty or merged.shape[0] == 0 or merged.shape[1] == 0:
                raise ValueError(
                    f"No merged matrix for {merged_attr!r}; please run select_features_merged() first"
                )
            features = merged.select_dtypes(include=[np.number])
            route = "feature_selected"

        if features.shape[0] < 2:
            raise ValueError("Need at least 2 cells for neighbors/clusters")
        if features.shape[1] < 1:
            raise ValueError("Need at least 1 feature column for neighbors/clusters")

        self._ensure_obs_index(features.index)
        return features, route

    def _targets(self, file_name: str | None = None, file_names: list[str] | None = None) -> dict[str, SCData]:
        if file_names is not None:
            return {name: self.data[name] for name in list(file_names)}
        if file_name is not None:
            return {file_name: self.data[file_name]}
        return self.data

    def _reset_global_results(self) -> None:
        self.global_metabolites = pd.DataFrame()
        self.global_alignment_detail = pd.DataFrame()
        self.ratio_curve = pd.DataFrame()
        self.ratio_selection = pd.DataFrame()
        self.pca_curve = pd.DataFrame()
        self.pca_selection = pd.DataFrame()
        self.merged_scaled_tic = pd.DataFrame()
        self.merged_scaled_anchor = pd.DataFrame()
        self.merged_scaled_gmean = pd.DataFrame()
        self.merged_norm_tic = pd.DataFrame()
        self.merged_norm_anchor = pd.DataFrame()
        self.merged_norm_gmean = pd.DataFrame()
        self.merged_feature_selected_tic = pd.DataFrame()
        self.merged_feature_selected_anchor = pd.DataFrame()
        self.merged_feature_selected_gmean = pd.DataFrame()
        self.feature_selection_merged_tic = pd.DataFrame()
        self.feature_selection_merged_anchor = pd.DataFrame()
        self.feature_selection_merged_gmean = pd.DataFrame()
        self.merged_cell_source = pd.DataFrame()
        self.pca_merged_tic = PCAResult()
        self.pca_merged_anchor = PCAResult()
        self.pca_merged_gmean = PCAResult()
        self.harmony_embeddings_tic = pd.DataFrame()
        self.harmony_embeddings_anchor = pd.DataFrame()
        self.harmony_embeddings_gmean = pd.DataFrame()
        self.obs = pd.DataFrame()
        self.neighbors = {}

    def load(self, path: str, file_name: str | None = None, data_type: str = 'thermo') -> None:
        self.data.update(load_data(path, file_name, data_type))
        self._dir = os.path.dirname(path) if os.path.isfile(path) else path
        logger.info('Loaded %d dataset(s).', len(self.data))

    def pre_process(
        self,
        offset: float | None = None,
        cut_range: tuple[float, float] | None = None,
        file_name: str | None = None,
        exclude_mz_ranges: list[tuple[float, float]] | None = None,
        apply_all: bool = True,
    ) -> None:
        if apply_all:
            if file_name is not None:
                logger.info("`apply_all=True` ignores `file_name=%s` in pre_process().", file_name)
            targets = self._targets()
        else:
            targets = self._targets(file_name=file_name)

        for dataset in targets.values():
            if offset is not None:
                dataset.set_offset(offset=offset)
            if cut_range is not None:
                dataset.cut(start=cut_range[0], end=cut_range[1])
            if exclude_mz_ranges is not None:
                dataset.exclude_mz_ranges(exclude_mz_ranges)

        self._reset_global_results()
        logger.info('Pre-process finished.')

    def gen_consensus(
        self,
        bin_step: float | None = None,
        min_bin_count: int | None = None,
        tol_da: float = 0.002,
        ppm: float = 5.0,
        cluster_width: float | None = None,
        assign_tol_max: float | None = None,
        min_occ: int = 3,
        merge2: bool = False,
        merge2_beta: float = 1.25,
        merge2_exclusive: float = 0.85,
        merge2_min_union: int = 3,
        file_name: str | None = None,
    ) -> None:
        for ms_data in self._targets(file_name=file_name).values():
            consensus, consensus_mz = build_consensus(
                ms_data.raw,
                bin_step=bin_step,
                min_bin_count=min_bin_count,
                tol_da=tol_da,
                ppm=ppm,
                cluster_width=cluster_width,
                assign_tol_max=assign_tol_max,
                min_occ=min_occ,
                merge2=merge2,
                merge2_beta=merge2_beta,
                merge2_exclusive=merge2_exclusive,
                merge2_min_union=merge2_min_union,
            )
            ms_data.consensus = consensus
            ms_data.consensus_mz = consensus_mz
            ms_data.mat = pd.DataFrame()
            ms_data.cell_events = pd.DataFrame()
            ms_data.metabolite_screen = pd.DataFrame()
            ms_data.metabolite_mat = pd.DataFrame()
            ms_data.metabolite_mz = np.array([], dtype=float)
            ms_data.aligned_metabolite_map = pd.DataFrame()
            ms_data.aligned_metabolite_mat = pd.DataFrame()
            ms_data.clear_norm_and_umap()

        self._reset_global_results()
        logger.info('Consensus generation finished.')

    def gen_mat(self, file_name: str | None = None) -> None:
        for ms_data in self._targets(file_name=file_name).values():
            scan_index = pd.Index(ms_data.raw.index.unique(), name='Scan')
            ms_data.mat = consensus_to_mat(ms_data.consensus, ms_data.consensus_mz, scan_index=scan_index)
            ms_data.cell_events = pd.DataFrame()
            ms_data.metabolite_screen = pd.DataFrame()
            ms_data.metabolite_mat = pd.DataFrame()
            ms_data.metabolite_mz = np.array([], dtype=float)
            ms_data.aligned_metabolite_map = pd.DataFrame()
            ms_data.aligned_metabolite_mat = pd.DataFrame()
            ms_data.clear_norm_and_umap()

        self._reset_global_results()
        logger.info('Matrix generation finished.')

    def gen_global_mat_alignment(
        self,
        tol_da: float = 0.002,
        ppm: float = 5.0,
        cluster_width: float | None = None,
        min_files: int = 1,
        merge2: bool = True,
        merge2_beta: float = 1.5,
        merge2_exclusive: float = 0.9,
        merge2_min_files: int = 2,
        weight: str = 'hybrid',
        file_names: list[str] | None = None,
    ) -> None:
        """Build a global shared m/z space from per-file consensus matrices.

        Aligns each file's consensus m/z into a common global space and rewrites
        ms_data.mat / ms_data.consensus / ms_data.consensus_mz for each file so
        that all downstream steps operate on the same shared feature set.

        This is the "enhanced shared-space construction" step (Step 5 in the
        standard workflow) and must be run after gen_mat() and before
        gen_cell_metabolites().

        Args:
            tol_da: Absolute m/z tolerance in Da for clustering.
            ppm: Relative m/z tolerance in ppm for clustering.
            cluster_width: Maximum cluster span in Da. Defaults to 2×tol_da.
            min_files: Minimum number of files a center must appear in to be kept.
            merge2: Whether to perform a second-pass merge of adjacent centers.
            merge2_beta: Tolerance multiplier for second-pass merge.
            merge2_exclusive: Minimum exclusive-file ratio to trigger a merge.
            merge2_min_files: Minimum union-file count required for a merge link.
            weight: Point-weight scheme passed to the aligner ('hybrid', 'occurrence', or 'ratio').
            file_names: Subset of file names to process. None processes all loaded files.
        """
        from scMAP.method.global_align import build_global_metabolite_alignment

        targets = self._targets(file_names=file_names)
        if not targets:
            raise ValueError('no dataset loaded')

        screen_dict: dict[str, pd.DataFrame] = {}
        mat_dict: dict[str, pd.DataFrame] = {}

        for file_name, ms_data in targets.items():
            if ms_data.mat.empty:
                raise ValueError(
                    f'dataset {file_name!r} has no mat; please run gen_mat() first'
                )
            mat = ms_data.mat.copy()
            mat.columns = mat.columns.astype(float)
            mat.columns.name = 'ConsensusMz'

            if ms_data.consensus.empty:
                screen = pd.DataFrame(
                    {
                        'ConsensusID': [f'{file_name}_M_{i + 1:06d}' for i in range(mat.shape[1])],
                        'ConsensusMz': mat.columns.to_numpy(dtype=float),
                        'Occurrence': 0,
                        'Keep': True,
                    }
                )
            else:
                src = ms_data.consensus.copy()
                if 'ConsensusID' not in src.columns:
                    src = src.reset_index()
                src = src[['ConsensusID', 'ConsensusMz', 'Occurrence']].drop_duplicates(subset=['ConsensusMz'])
                screen = pd.DataFrame({'ConsensusMz': mat.columns.to_numpy(dtype=float)}).merge(
                    src, on='ConsensusMz', how='left'
                )
                missing = screen['ConsensusID'].isna()
                if missing.any():
                    screen.loc[missing, 'ConsensusID'] = [
                        f'{file_name}_M_{i + 1:06d}' for i in range(int(missing.sum()))
                    ]
                screen['Occurrence'] = screen['Occurrence'].fillna(0).astype(int)
                screen['Keep'] = True

            screen_dict[file_name] = screen[['ConsensusID', 'ConsensusMz', 'Occurrence', 'Keep']]
            mat_dict[file_name] = mat

        global_metabolites, alignment_detail, aligned_mat_dict, aligned_map_dict = build_global_metabolite_alignment(
            metabolite_screen_dict=screen_dict,
            metabolite_mat_dict=mat_dict,
            tol_da=tol_da,
            ppm=ppm,
            cluster_width=cluster_width,
            min_files=min_files,
            merge2=merge2,
            merge2_beta=merge2_beta,
            merge2_exclusive=merge2_exclusive,
            merge2_min_files=merge2_min_files,
            weight=weight,
        )

        if global_metabolites.empty:
            raise ValueError('Global mat alignment produced no shared metabolites')

        global_mz = global_metabolites['GlobalMz'].to_numpy(dtype=float)
        global_consensus = pd.DataFrame(
            {
                'ConsensusID': [f'GLB_{i + 1:06d}' for i in range(global_mz.size)],
                'ConsensusMz': global_mz,
                'Occurrence': global_metabolites['FileOccurrence'].fillna(0).to_numpy(dtype=int),
            }
        )

        for file_name, ms_data in targets.items():
            aligned = aligned_mat_dict[file_name].copy()
            aligned.columns = aligned.columns.astype(float)
            aligned.columns.name = 'ConsensusMz'
            ms_data.mat = aligned
            ms_data.consensus = global_consensus.copy()
            ms_data.consensus_mz = global_mz.copy()
            ms_data.aligned_metabolite_map = aligned_map_dict.get(file_name, pd.DataFrame()).copy()
            ms_data.cell_events = pd.DataFrame()
            ms_data.metabolite_screen = pd.DataFrame()
            ms_data.metabolite_mat = pd.DataFrame()
            ms_data.metabolite_mz = np.array([], dtype=float)
            ms_data.aligned_metabolite_mat = pd.DataFrame()
            ms_data.clear_norm_and_umap()

        self._reset_global_results()
        self.global_metabolites = global_metabolites.copy()
        self.global_alignment_detail = alignment_detail.copy()

        logger.info(
            'Global mat alignment finished. Global shared metabolite space size: %d', global_mz.size
        )
        print(f'Global shared metabolite space size: {global_mz.size}')

    def gen_cell_metabolites(
        self,
        anchor_mz: float,
        cutoff: float | None = None,
        cutoff_ratio: float | dict[str, float | None | dict[str, object]] | None = 0.1,
        strict: bool = True,
        peak_ratio: float = 0.85,
        max_scans: int | None = None,
        event_reduce: str = 'apex',
        min_ratio: float | str = 3.0,
        ratio_range: tuple[float, float] = (1.0, 5.0),
        ratio_step: float = 0.1,
        ratio_stat: str = 'median',
        screen_method: str = 'ratio',
        pca_loading_threshold: float | str = 'auto',
        pca_threshold_range: tuple[float, float] | None = None,
        pca_grid_size: int = 50,
        pca_threshold_stat: str = 'median',
        pca_max_components: int = 10,
        file_name: str | None = None,
    ) -> None:
        method = str(screen_method).lower()
        if method not in {'ratio', 'pca', 'none'}:
            raise ValueError("screen_method must be one of: 'ratio', 'pca', 'none'")

        targets = self._targets(file_name=file_name)
        prepared: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
        cutoff_ratio_by_file: dict[str, float | None] | None = None
        file_annotations: dict[str, dict[str, object]] = {}
        if isinstance(cutoff_ratio, dict):
            cutoff_ratio_by_file = {}
            unknown_files = sorted(set(cutoff_ratio.keys()) - set(targets.keys()))
            if unknown_files:
                raise ValueError(
                    f'cutoff_ratio has unknown file names: {unknown_files}; available files: {list(targets.keys())}'
                )
            missing_files = sorted(set(targets.keys()) - set(cutoff_ratio.keys()))
            if missing_files:
                raise ValueError(
                    f'cutoff_ratio is missing file names: {missing_files}; please provide one cutoff_ratio per file'
                )
            for k, v in cutoff_ratio.items():
                file_key = str(k)
                if isinstance(v, dict):
                    ratio_value = v.get('ratio', v.get('cutoff_ratio'))
                    cutoff_ratio_by_file[file_key] = (None if ratio_value is None else float(ratio_value))
                    ann = {str(kk): vv for kk, vv in v.items() if str(kk) not in {'ratio', 'cutoff_ratio'}}
                    if ann:
                        file_annotations[file_key] = ann
                else:
                    cutoff_ratio_by_file[file_key] = (None if v is None else float(v))

        if isinstance(cutoff_ratio, dict):
            # Replace previous annotation config when file-level config is explicitly provided.
            self._file_obs_annotations = {str(k): dict(v) for k, v in file_annotations.items()}

        for name, ms_data in targets.items():
            if ms_data.mat.empty:
                if ms_data.consensus.empty or ms_data.consensus_mz.size == 0:
                    raise ValueError('mat is empty; please run gen_consensus() and gen_mat() first')
                scan_index = pd.Index(ms_data.raw.index.unique(), name='Scan')
                ms_data.mat = consensus_to_mat(ms_data.consensus, ms_data.consensus_mz, scan_index=scan_index)

            current_cutoff_ratio = (
                cutoff_ratio_by_file[name] if cutoff_ratio_by_file is not None else cutoff_ratio
            )
            prepared[name] = build_cell_metabolite_screen(
                mat=ms_data.mat,
                consensus=ms_data.consensus,
                raw=ms_data.raw,
                anchor_mz=anchor_mz,
                cutoff=cutoff,
                cutoff_ratio=current_cutoff_ratio,
                strict=strict,
                peak_ratio=peak_ratio,
                max_scans=max_scans,
                event_reduce=event_reduce,
                pca_max_components=pca_max_components,
            )

        self.ratio_curve = pd.DataFrame()
        self.ratio_selection = pd.DataFrame()
        self.pca_curve = pd.DataFrame()
        self.pca_selection = pd.DataFrame()
        if method == 'ratio':
            if isinstance(min_ratio, str):
                if min_ratio.lower() != 'auto':
                    raise ValueError("min_ratio must be a positive number or 'auto'")
                screen_dict = {name: prepared[name][1] for name in prepared}
                ratio_curve, selected_ratio = build_min_ratio_curve(
                    screen_dict=screen_dict,
                    ratio_range=ratio_range,
                    ratio_step=ratio_step,
                    ratio_stat=ratio_stat,
                )
                self.ratio_curve = ratio_curve
                self.ratio_selection = build_ratio_selection_table(
                    selected_ratio=selected_ratio,
                    mode='auto',
                    ratio_range=ratio_range,
                    ratio_step=ratio_step,
                    ratio_stat=ratio_stat,
                    file_count=len(targets),
                )
                selected_min_ratio = float(selected_ratio)
            else:
                selected_min_ratio = float(min_ratio)
                if selected_min_ratio <= 0:
                    raise ValueError('min_ratio must be > 0')
                self.ratio_selection = build_ratio_selection_table(
                    selected_ratio=selected_min_ratio,
                    mode='manual',
                    ratio_range=None,
                    ratio_step=None,
                    ratio_stat=None,
                    file_count=len(targets),
                )

            for name, ms_data in targets.items():
                cell_events, screen_base, cell_mat = prepared[name]
                metabolite_screen, metabolite_mat, metabolite_mz = apply_min_ratio_filter(
                    screen=screen_base,
                    cell_mat=cell_mat,
                    min_ratio=selected_min_ratio,
                )
                ms_data.cell_events = cell_events
                ms_data.metabolite_screen = metabolite_screen
                ms_data.metabolite_mat = metabolite_mat
                ms_data.metabolite_mz = metabolite_mz
                ms_data.aligned_metabolite_map = pd.DataFrame()
                ms_data.aligned_metabolite_mat = pd.DataFrame()
                ms_data.clear_norm_and_umap()

            logger.info('Cell-metabolite screening finished with ratio mode. Selected min_ratio = %.4f', selected_min_ratio)
        elif method == 'pca':
            # region agent log
            _debug_log(
                'H4',
                'scMAP/core/process.py:gen_cell_metabolites:pca-branch-entry',
                'Entered PCA screening branch',
                {
                    'target_count': len(targets),
                    'pca_loading_threshold': str(pca_loading_threshold),
                    'pca_threshold_range': None if pca_threshold_range is None else list(pca_threshold_range),
                    'pca_grid_size': int(pca_grid_size),
                    'pca_threshold_stat': str(pca_threshold_stat),
                },
            )
            # endregion
            if isinstance(pca_loading_threshold, str):
                if pca_loading_threshold.lower() != 'auto':
                    raise ValueError("pca_loading_threshold must be a positive number or 'auto'")
                screen_dict = {name: prepared[name][1] for name in prepared}
                pca_curve, selected_threshold = build_pca_loading_curve(
                    screen_dict=screen_dict,
                    threshold_range=pca_threshold_range,
                    grid_size=pca_grid_size,
                    threshold_stat=pca_threshold_stat,
                )
                self.pca_curve = pca_curve
                self.pca_selection = build_pca_selection_table(
                    selected_threshold=selected_threshold,
                    mode='auto',
                    threshold_range=pca_threshold_range,
                    grid_size=pca_grid_size,
                    file_count=len(targets),
                )
                selected_loading_threshold = float(selected_threshold)
                # region agent log
                _debug_log(
                    'H1',
                    'scMAP/core/process.py:gen_cell_metabolites:pca-auto-selected',
                    'Auto PCA loading threshold selected',
                    {
                        'selected_loading_threshold': selected_loading_threshold,
                        'pca_curve_rows': int(len(pca_curve)),
                    },
                )
                # endregion
            else:
                selected_loading_threshold = float(pca_loading_threshold)
                if selected_loading_threshold <= 0:
                    raise ValueError('pca_loading_threshold must be > 0')
                self.pca_selection = build_pca_selection_table(
                    selected_threshold=selected_loading_threshold,
                    mode='manual',
                    threshold_range=None,
                    grid_size=None,
                    file_count=len(targets),
                )

            for name, ms_data in targets.items():
                cell_events, screen_base, cell_mat = prepared[name]
                metabolite_screen, metabolite_mat, metabolite_mz = apply_pca_loading_filter(
                    screen=screen_base,
                    cell_mat=cell_mat,
                    loading_threshold=selected_loading_threshold,
                )
                # region agent log
                _debug_log(
                    'H3',
                    'scMAP/core/process.py:gen_cell_metabolites:pca-file-result',
                    'PCA filter per-file result',
                    {
                        'file_name': name,
                        'cell_events_rows': int(len(cell_events)),
                        'screen_base_rows': int(len(screen_base)),
                        'cell_mat_shape': [int(cell_mat.shape[0]), int(cell_mat.shape[1])],
                        'metabolite_screen_rows': int(len(metabolite_screen)),
                        'metabolite_mat_shape': [int(metabolite_mat.shape[0]), int(metabolite_mat.shape[1])],
                        'kept_mz_count': int(metabolite_mz.size),
                    },
                )
                # endregion
                ms_data.cell_events = cell_events
                ms_data.metabolite_screen = metabolite_screen
                ms_data.metabolite_mat = metabolite_mat
                ms_data.metabolite_mz = metabolite_mz
                ms_data.aligned_metabolite_map = pd.DataFrame()
                ms_data.aligned_metabolite_mat = pd.DataFrame()
                ms_data.clear_norm_and_umap()

            logger.info(
                'Cell-metabolite screening finished with PCA mode. Selected Cell-PC loading threshold = %.6f',
                selected_loading_threshold,
            )
        else:
            for name, ms_data in targets.items():
                cell_events, screen_base, cell_mat = prepared[name]
                metabolite_screen = screen_base.copy()
                if 'Keep' not in metabolite_screen.columns:
                    metabolite_screen['Keep'] = True
                else:
                    metabolite_screen['Keep'] = True
                metabolite_mat = cell_mat.copy()
                metabolite_mat.columns.name = 'ConsensusMz'
                metabolite_mz = metabolite_screen['ConsensusMz'].to_numpy(dtype=float) if not metabolite_screen.empty else np.array([], dtype=float)

                ms_data.cell_events = cell_events
                ms_data.metabolite_screen = metabolite_screen
                ms_data.metabolite_mat = metabolite_mat
                ms_data.metabolite_mz = metabolite_mz
                ms_data.aligned_metabolite_map = pd.DataFrame()
                ms_data.aligned_metabolite_mat = pd.DataFrame()
                ms_data.clear_norm_and_umap()

            logger.info(
                'Cell-metabolite screening finished with no pre-filter mode. All per-file features are kept before cross-file alignment.'
            )

        self.global_metabolites = pd.DataFrame()
        self.global_alignment_detail = pd.DataFrame()

    def screen_pca_vote(
        self,
        vote_min_true_files: int = 2,
        threshold_range: tuple[float, float] | None = None,
        grid_size: int = 50,
        threshold_stat: str = 'median',
        normalization_modes: str | list[str] | tuple[str, ...] | None = ('tic', 'anchor'),
        file_names: list[str] | None = None,
    ) -> None:
        """PCA-loading-based feature selection with cross-file voting.

        Must be called after gen_cell_metabolites(screen_method='none').

        For each file, metabolites are kept when:
          - CellNonzeroScans > 0, AND
          - CellPcLoading >= auto-selected threshold (from PCA loading curve).

        A metabolite then survives globally only if it passes the per-file
        filter in at least ``vote_min_true_files`` files.

        After filtering, aligned_metabolite_mat, aligned_metabolite_mat_norm_tic,
        and aligned_metabolite_mat_norm_anchor are rebuilt on the global feature set.

        Args:
            vote_min_true_files: Minimum number of files in which a metabolite must
                pass the per-file PCA-loading filter to be kept globally.
            threshold_range: Optional (min, max) search range for the PCA loading
                threshold curve. None uses the auto range.
            grid_size: Number of grid points for the threshold search curve.
            threshold_stat: Statistic used to aggregate per-file feature counts
                ('median' or 'mean').
            normalization_modes: Which normalization matrices to compute.
                'tic' → aligned_metabolite_mat_norm_tic,
                'anchor' → aligned_metabolite_mat_norm_anchor.
                Pass None or an empty sequence to skip normalization.
            file_names: Subset of file names to process. None processes all loaded files.
        """
        targets = self._targets(file_names=file_names)
        for name, ms_data in targets.items():
            if ms_data.metabolite_screen.empty:
                raise ValueError(
                    f'dataset {name!r} has no metabolite screening result; '
                    'please run gen_cell_metabolites(screen_method="none") first'
                )

        modes = _parse_normalization_modes(normalization_modes)

        # Step 1: build PCA loading curve and select threshold
        screen_dict_pca = {name: ms_data.metabolite_screen.copy() for name, ms_data in targets.items()}
        pca_curve, selected_threshold = build_pca_loading_curve(
            screen_dict=screen_dict_pca,
            threshold_range=threshold_range,
            grid_size=grid_size,
            threshold_stat=threshold_stat,
        )
        self.pca_curve = pca_curve
        self.pca_selection = build_pca_selection_table(
            selected_threshold=selected_threshold,
            mode='auto',
            threshold_range=threshold_range,
            grid_size=grid_size,
            file_count=len(targets),
        )

        # Step 2: per-file Keep based on PCA loading threshold
        for ms_data in targets.values():
            screen = ms_data.metabolite_screen.copy()
            loading = screen['CellPcLoading'].to_numpy(dtype=float)
            cell_nonzero = screen['CellNonzeroScans'].to_numpy(dtype=int) > 0
            keep = cell_nonzero & np.isfinite(loading) & (loading >= float(selected_threshold))
            screen['Keep'] = keep
            ms_data.metabolite_screen = screen

        # Step 3: cross-file voting
        per_file_keep: dict[str, pd.Series] = {}
        for name, ms_data in targets.items():
            screen = ms_data.metabolite_screen
            keep_series = screen.set_index('ConsensusMz')['Keep'].astype(bool)
            per_file_keep[name] = keep_series

        keep_df = pd.concat(per_file_keep, axis=1).fillna(False)
        true_counts = keep_df.sum(axis=1)
        global_keep_mz = keep_df.index[true_counts >= int(vote_min_true_files)].to_numpy(dtype=float)
        global_keep_mz_sorted = np.sort(global_keep_mz)

        # Step 4: write GlobalVoteKeep and filter metabolite_mat per file
        for ms_data in targets.values():
            screen = ms_data.metabolite_screen.copy()
            screen['GlobalVoteKeep'] = screen['ConsensusMz'].isin(global_keep_mz)
            screen['Keep'] = screen['GlobalVoteKeep'].astype(bool)
            ms_data.metabolite_screen = screen

            keep_mask = ms_data.metabolite_mat.columns.astype(float).isin(global_keep_mz)
            ms_data.metabolite_mat = ms_data.metabolite_mat.loc[:, keep_mask]
            ms_data.metabolite_mz = ms_data.metabolite_mat.columns.to_numpy(dtype=float)

        # Step 5: rebuild aligned mats and normalization matrices
        for file_name, ms_data in targets.items():
            aligned = ms_data.metabolite_mat.copy()
            aligned.columns = aligned.columns.astype(float)
            aligned = aligned.reindex(columns=global_keep_mz_sorted, fill_value=0.0).astype(float)
            aligned.columns.name = 'GlobalMz'
            ms_data.aligned_metabolite_mat = aligned

            if 'tic' in modes:
                ms_data.aligned_metabolite_mat_norm_tic = _normalize_aligned_mat_by_denominator(
                    aligned_mat=aligned,
                    cell_events=ms_data.cell_events,
                    denominator_column='NormalizationTIC',
                )
            else:
                ms_data.aligned_metabolite_mat_norm_tic = pd.DataFrame(index=aligned.index.copy())

            if 'anchor' in modes:
                ms_data.aligned_metabolite_mat_norm_anchor = _normalize_aligned_mat_by_denominator(
                    aligned_mat=aligned,
                    cell_events=ms_data.cell_events,
                    denominator_column='NormalizationAnchorIntensity',
                )
            else:
                ms_data.aligned_metabolite_mat_norm_anchor = pd.DataFrame(index=aligned.index.copy())

            ms_data.aligned_metabolite_mat_norm_gmean = pd.DataFrame(index=aligned.index.copy())
            ms_data.aligned_metabolite_mat_scaled_tic = pd.DataFrame()
            ms_data.aligned_metabolite_mat_scaled_anchor = pd.DataFrame()
            ms_data.aligned_metabolite_mat_scaled_gmean = pd.DataFrame()
            for mode in _NORM_MODES:
                setattr(ms_data, f'umap_{mode}', pd.DataFrame())
                setattr(ms_data, f'umap_{mode}_metabolites', pd.DataFrame())
                setattr(ms_data, f'umap_{mode}_norm', pd.DataFrame())
                setattr(ms_data, f'umap_{mode}_harmony', pd.DataFrame())
            screen_keep = ms_data.metabolite_screen[ms_data.metabolite_screen['Keep'].fillna(False)].copy()
            if screen_keep.empty:
                ms_data.aligned_metabolite_map = pd.DataFrame(
                    columns=['File', 'LocalMetaboliteID', 'LocalMz', 'Assigned',
                             'GlobalMetaboliteID', 'GlobalMz', 'DeltaDa', 'DeltaPPM']
                )
            else:
                map_df = pd.DataFrame(
                    {
                        'File': file_name,
                        'LocalMetaboliteID': screen_keep['ConsensusID'].astype(str).to_numpy(),
                        'LocalMz': screen_keep['ConsensusMz'].astype(float).to_numpy(),
                    }
                )
                map_df['Assigned'] = True
                map_df['GlobalMz'] = map_df['LocalMz']
                map_df['GlobalMetaboliteID'] = [
                    f'GLB_{i + 1:06d}'
                    for i in np.searchsorted(
                        global_keep_mz_sorted, map_df['GlobalMz'].to_numpy(dtype=float)
                    )
                ]
                map_df['DeltaDa'] = 0.0
                map_df['DeltaPPM'] = 0.0
                ms_data.aligned_metabolite_map = map_df

        # Step 6: build global summary
        if global_keep_mz_sorted.size > 0:
            file_occ = keep_df.reindex(global_keep_mz_sorted).sum(axis=1).to_numpy(dtype=int)
            self.global_metabolites = pd.DataFrame(
                {
                    'GlobalMetaboliteID': [f'GLB_{i + 1:06d}' for i in range(global_keep_mz_sorted.size)],
                    'GlobalMz': global_keep_mz_sorted,
                    'FileOccurrence': file_occ,
                }
            )
        else:
            self.global_metabolites = pd.DataFrame(columns=['GlobalMetaboliteID', 'GlobalMz', 'FileOccurrence'])

        detail_frames = [
            ms_data.aligned_metabolite_map
            for ms_data in targets.values()
            if not ms_data.aligned_metabolite_map.empty
        ]
        self.global_alignment_detail = (
            pd.concat(detail_frames, ignore_index=True)
            if detail_frames
            else pd.DataFrame(
                columns=['File', 'LocalMetaboliteID', 'LocalMz', 'Assigned',
                         'GlobalMetaboliteID', 'GlobalMz', 'DeltaDa', 'DeltaPPM']
            )
        )

        logger.info(
            'ScreenPcaVote finished. vote_min_true_files=%d, threshold=%.6f, kept_metabolites=%d.',
            int(vote_min_true_files),
            float(selected_threshold),
            int(global_keep_mz_sorted.size),
        )

    def gen_global_metabolite_alignment(
        self,
        tol_da: float = 0.002,
        ppm: float = 5.0,
        cluster_width: float | None = None,
        min_files: int = 1,
        merge2: bool = True,
        merge2_beta: float = 1.25,
        merge2_exclusive: float = 0.85,
        merge2_min_files: int = 2,
        min_freq_all_files: float | None = None,
        weight: str = 'hybrid',
        normalization_modes: str | list[str] | tuple[str, ...] | None = None,
        file_names: list[str] | None = None,
    ) -> None:
        if not self.data:
            raise ValueError('no dataset loaded')

        modes = _parse_normalization_modes(normalization_modes)
        targets = self._targets(file_names=file_names)
        for name, ms_data in targets.items():
            if ms_data.metabolite_screen.empty or ms_data.metabolite_mat.empty:
                raise ValueError(
                    f'dataset {name!r} has no metabolite screening result; please run gen_cell_metabolites() first'
                )

        screen_dict = {name: ms_data.metabolite_screen for name, ms_data in targets.items()}
        metabolite_mat_dict = {name: ms_data.metabolite_mat for name, ms_data in targets.items()}

        global_metabolites, alignment_detail, aligned_mat_dict, aligned_map_dict = build_global_metabolite_alignment(
            metabolite_screen_dict=screen_dict,
            metabolite_mat_dict=metabolite_mat_dict,
            tol_da=tol_da,
            ppm=ppm,
            cluster_width=cluster_width,
            min_files=min_files,
            merge2=merge2,
            merge2_beta=merge2_beta,
            merge2_exclusive=merge2_exclusive,
            merge2_min_files=merge2_min_files,
            min_freq_all_files=min_freq_all_files,
            weight=weight,
        )

        self.global_metabolites = global_metabolites
        self.global_alignment_detail = alignment_detail
        for name, ms_data in targets.items():
            aligned_mat = aligned_mat_dict.get(name, pd.DataFrame(index=ms_data.metabolite_mat.index.copy()))
            ms_data.aligned_metabolite_map = aligned_map_dict.get(name, pd.DataFrame())
            ms_data.aligned_metabolite_mat = aligned_mat
            if 'tic' in modes:
                ms_data.aligned_metabolite_mat_norm_tic = _normalize_aligned_mat_by_denominator(
                    aligned_mat=aligned_mat,
                    cell_events=ms_data.cell_events,
                    denominator_column='NormalizationTIC',
                )
                ms_data.aligned_metabolite_mat_scaled_tic = pd.DataFrame()
            else:
                ms_data.aligned_metabolite_mat_norm_tic = pd.DataFrame(index=aligned_mat.index.copy())
                ms_data.aligned_metabolite_mat_scaled_tic = pd.DataFrame(index=aligned_mat.index.copy())
            if 'anchor' in modes:
                ms_data.aligned_metabolite_mat_norm_anchor = _normalize_aligned_mat_by_denominator(
                    aligned_mat=aligned_mat,
                    cell_events=ms_data.cell_events,
                    denominator_column='NormalizationAnchorIntensity',
                )
                ms_data.aligned_metabolite_mat_scaled_anchor = pd.DataFrame()
            else:
                ms_data.aligned_metabolite_mat_norm_anchor = pd.DataFrame(index=aligned_mat.index.copy())
                ms_data.aligned_metabolite_mat_scaled_anchor = pd.DataFrame(index=aligned_mat.index.copy())
            ms_data.aligned_metabolite_mat_norm_gmean = pd.DataFrame(index=aligned_mat.index.copy())
            ms_data.aligned_metabolite_mat_scaled_gmean = pd.DataFrame(index=aligned_mat.index.copy())
            for mode in _NORM_MODES:
                setattr(ms_data, f'umap_{mode}', pd.DataFrame())
                setattr(ms_data, f'umap_{mode}_metabolites', pd.DataFrame())
                setattr(ms_data, f'umap_{mode}_norm', pd.DataFrame())
                setattr(ms_data, f'umap_{mode}_harmony', pd.DataFrame())

        logger.info('Global metabolite alignment finished.')

    def scale_data(
        self,
        data_type: str = 'aligned_metabolite_mat_norm_tic',
        file_name: str | None = None,
        center: bool = True,
        scale: bool = True,
        clip_value: float | None = None,
    ) -> None:
        mapping = {f'aligned_metabolite_mat_norm_{mode}': f'aligned_metabolite_mat_scaled_{mode}' for mode in _NORM_MODES}
        if data_type not in mapping:
            raise ValueError(
                "data_type must be one of: "
                + ", ".join(repr(k) for k in mapping)
            )
        target_field = mapping[data_type]

        for name, ms_data in self._targets(file_name=file_name).items():
            source_mat = getattr(ms_data, data_type)
            if ms_data.aligned_metabolite_mat.empty:
                raise ValueError(
                    f'dataset {name!r} has no aligned metabolite matrix; please run gen_global_metabolite_alignment() first'
                )
            if source_mat.empty and source_mat.shape[1] == 0:
                raise ValueError(
                    f'dataset {name!r} has no normalized matrix for {data_type!r}; '
                    'please include the corresponding normalization mode in gen_global_metabolite_alignment()'
                )
            scaled_mat = scale_matrix(source_mat, center=center, scale=scale, clip_value=clip_value)
            setattr(ms_data, target_field, scaled_mat)
            if target_field == 'aligned_metabolite_mat_scaled_tic':
                ms_data.pca_tic = PCAResult()
            else:
                ms_data.pca_anchor = PCAResult()

        logger.info(
            'ScaleData finished for %s (center=%s, scale=%s, clip_value=%s).',
            data_type,
            center,
            scale,
            clip_value,
        )

    def scale_merged_norm(
        self,
        data_type: str = 'merged_norm_tic',
        center: bool = True,
        scale: bool = True,
        clip_value: float | None = None,
        sync_per_file_scaled: bool = True,
    ) -> pd.DataFrame:
        """Z-score metabolite columns on the merged norm matrix (global across all cells / files).

        Preferred over per-file ``scale_data`` + ``merge_scaled_data`` when integrating batches.

        Args:
            data_type: ``merged_norm_tic``, ``merged_norm_anchor``, or ``merged_norm_gmean``.
            center: Subtract global column means.
            scale: Divide by global column std (within merged matrix).
            clip_value: Optional symmetric clip after scaling.
            sync_per_file_scaled: If True, write each file's slice to ``aligned_metabolite_mat_scaled_*``.

        Returns:
            The merged scaled matrix (same multi-index as the norm input).
        """
        mapping = {
            f'merged_norm_{mode}': (f'merged_scaled_{mode}', f'aligned_metabolite_mat_scaled_{mode}')
            for mode in _NORM_MODES
        }
        if data_type not in mapping:
            raise ValueError(
                "data_type must be one of: " + ", ".join(repr(k) for k in mapping)
            )

        target_attr, per_file_scaled_field = mapping[data_type]
        merged_norm = getattr(self, data_type)
        if merged_norm.empty or merged_norm.shape[0] == 0 or merged_norm.shape[1] == 0:
            raise ValueError(
                f'No merged norm matrix for {data_type!r}; please run merge_norm_data() for the matching mode first'
            )

        feature_block = merged_norm.select_dtypes(include=[np.number])
        if feature_block.shape[1] == 0:
            raise ValueError(f'{data_type!r} has no numeric metabolite columns')

        scaled_numeric = scale_matrix(feature_block, center=center, scale=scale, clip_value=clip_value)
        merged_scaled = merged_norm.copy()
        merged_scaled.loc[:, scaled_numeric.columns] = scaled_numeric.to_numpy(dtype=float, copy=False)

        setattr(self, target_attr, merged_scaled)
        mode = target_attr.removeprefix('merged_scaled_')
        setattr(self, f'merged_feature_selected_{mode}', pd.DataFrame())
        setattr(self, f'feature_selection_merged_{mode}', pd.DataFrame())
        setattr(self, f'pca_merged_{mode}', PCAResult())
        setattr(self, f'harmony_embeddings_{mode}', pd.DataFrame())
        for ms_data in self.data.values():
            setattr(ms_data, f'umap_{mode}_metabolites', pd.DataFrame())
            setattr(ms_data, f'umap_{mode}', pd.DataFrame())
            setattr(ms_data, f'umap_{mode}_harmony', pd.DataFrame())

        if sync_per_file_scaled:
            file_level = merged_scaled.index.get_level_values(0)
            for fname in file_level.unique():
                name = str(fname)
                ms_data = self.data.get(name)
                if ms_data is None:
                    continue
                try:
                    block = merged_scaled.xs(name, level='File', drop_level=True)
                except KeyError:
                    logger.warning('File %r missing from merged scaled matrix', name)
                    continue
                idx = ms_data.aligned_metabolite_mat.index
                cols = ms_data.aligned_metabolite_mat.columns
                synced = block.reindex(index=idx, columns=cols)
                setattr(ms_data, per_file_scaled_field, synced)

        logger.info(
            'ScaleMergedNorm finished for %s → %s (center=%s, scale=%s, sync_per_file_scaled=%s).',
            data_type,
            target_attr,
            center,
            scale,
            sync_per_file_scaled,
        )
        return merged_scaled

    def select_features_merged(
        self,
        data_type: str = 'merged_scaled_tic',
        n_components: int = 30,
        loading_threshold: float | str = 'auto',
        threshold_stat: str = 'median',
        threshold_quantile: float = 0.75,
        min_features: int = 50,
    ) -> pd.DataFrame:
        """Select merged features with PCA loading statistics (column subset only, no zero fill)."""
        mapping = {
            f'merged_scaled_{mode}': (f'merged_feature_selected_{mode}', f'feature_selection_merged_{mode}')
            for mode in _NORM_MODES
        }
        if data_type not in mapping:
            raise ValueError(
                "data_type must be one of: " + ", ".join(repr(k) for k in mapping)
            )

        target_attr, summary_attr = mapping[data_type]
        source = getattr(self, data_type)
        if source.empty or source.shape[0] == 0 or source.shape[1] == 0:
            raise ValueError(
                f'No merged matrix for {data_type!r}; please run merge_scaled_data() or scale_merged_norm() first'
            )

        features = source.select_dtypes(include=[np.number])
        if features.shape[1] == 0:
            raise ValueError(f'{data_type!r} has no numeric columns for feature selection')

        payload = run_pca_matrix(
            features.reset_index(drop=True),
            n_components=int(n_components),
            center=False,
            scale=False,
        )
        loadings = payload['feature_loadings']
        variance_ratio = np.asarray(payload['explained_variance_ratio'], dtype=float)
        use_components = min(loadings.shape[1], variance_ratio.size)
        if use_components <= 0:
            raise ValueError('PCA returned no valid components for feature selection')

        loadings_used = loadings.iloc[:, :use_components]
        weights = variance_ratio[:use_components].copy()
        if not np.isfinite(weights).all() or float(weights.sum()) <= 0:
            weights = np.ones(use_components, dtype=float)
        weights = weights / float(weights.sum())

        score_values = np.abs(loadings_used.to_numpy(dtype=float)) @ weights
        scores = pd.Series(score_values, index=loadings_used.index, name='WeightedAbsLoading')
        finite_scores = scores[np.isfinite(scores)]
        if finite_scores.empty:
            raise ValueError('All loading scores are non-finite; cannot select features')

        stat_mode = str(threshold_stat).strip().lower()
        if isinstance(loading_threshold, str):
            if loading_threshold.lower() != 'auto':
                raise ValueError("loading_threshold must be a positive number or 'auto'")
            if stat_mode == 'median':
                threshold = float(np.median(finite_scores.to_numpy(dtype=float)))
            elif stat_mode == 'mean':
                threshold = float(np.mean(finite_scores.to_numpy(dtype=float)))
            elif stat_mode == 'quantile':
                q = float(threshold_quantile)
                if q <= 0 or q >= 1:
                    raise ValueError('threshold_quantile must be in (0, 1) when threshold_stat="quantile"')
                threshold = float(np.quantile(finite_scores.to_numpy(dtype=float), q))
            else:
                raise ValueError("threshold_stat must be one of: 'median', 'mean', 'quantile'")
            mode = 'auto'
        else:
            threshold = float(loading_threshold)
            if threshold <= 0:
                raise ValueError('loading_threshold must be > 0')
            mode = 'manual'

        selected = scores >= float(threshold)
        target_count = max(1, int(min_features))
        if int(np.count_nonzero(selected.to_numpy(dtype=bool))) < target_count:
            top_idx = scores.sort_values(ascending=False).head(target_count).index
            selected = scores.index.isin(top_idx)

        selected_columns = scores.index[selected].tolist()
        if not selected_columns:
            selected_columns = [scores.sort_values(ascending=False).index[0]]

        selected_block = source.loc[:, selected_columns].copy()
        setattr(self, target_attr, selected_block)

        summary = pd.DataFrame(
            {
                'Feature': scores.index.astype(str),
                'WeightedAbsLoading': scores.to_numpy(dtype=float),
                'Selected': np.asarray(selected, dtype=bool),
            }
        ).sort_values('WeightedAbsLoading', ascending=False, kind='mergesort')
        summary['Mode'] = mode
        summary['Threshold'] = float(threshold)
        summary['SourceDataType'] = data_type
        summary['SelectedFeatureCount'] = int(np.count_nonzero(summary['Selected'].to_numpy(dtype=bool)))
        setattr(self, summary_attr, summary.reset_index(drop=True))

        logger.info(
            'SelectFeaturesMerged finished for %s → %s (selected=%s/%s, mode=%s, threshold=%.6f).',
            data_type,
            target_attr,
            int(np.count_nonzero(summary['Selected'].to_numpy(dtype=bool))),
            int(summary.shape[0]),
            mode,
            float(threshold),
        )
        return selected_block

    def run_umap(
        self,
        reduction: str = 'pca_merged_tic',
        embedding_source: str = 'pca',
        n_components: int = 2,
        n_neighbors: int = 15,
        min_dist: float = 0.3,
        random_state: int = 0,
        file_name: str | None = None,
        joint: bool = True,
    ) -> None:
        """Run UMAP on merged PCA, merged scaled metabolites, or merged norm-only metabolites.

        By default (``joint=True`` and ``file_name is None``), fits **one** UMAP on all cells and
        splits coordinates per file so cross-file plots are comparable. Set ``joint=False`` to
        restore the legacy per-file fit (not recommended for batch integration).

        Args:
            reduction: 'pca_merged_tic', 'pca_merged_anchor', or 'pca_merged_gmean'.
            embedding_source: 'pca' — merged PCA cell embeddings → umap_*.
                'harmony' — Harmony-corrected PCA embeddings → umap_*_harmony (run ``run_harmony_merged`` first).
                'scaled_matrix' — merged_scaled_* (aligned + norm + scale) → umap_*_metabolites.
                'norm_matrix' — merged_norm_* (aligned + norm only, no scale/PCA) → umap_*_norm.
            n_components: Number of UMAP dimensions (typically 2).
            n_neighbors: Number of neighbors for local connectivity.
            min_dist: Minimum distance between embedded points.
            random_state: Random seed for reproducibility.
            file_name: Specific file to process. If None, process all files.
            joint: If True (default), single UMAP on all rows when ``file_name`` is None.
        """
        from scMAP.method import run_umap as run_umap_func

        mode = _require_reduction_mode(reduction)
        src_key = self._normalize_embedding_source_key(embedding_source)

        pca_field_map = {f'pca_merged_{m}': f'umap_{m}' for m in _NORM_MODES}
        harmony_umap_field_map = {f'pca_merged_{m}': f'umap_{m}_harmony' for m in _NORM_MODES}
        merged_scaled_attr = {f'pca_merged_{m}': f'merged_scaled_{m}' for m in _NORM_MODES}
        merged_norm_attr = {f'pca_merged_{m}': f'merged_norm_{m}' for m in _NORM_MODES}
        merged_selected_attr = {f'pca_merged_{m}': f'merged_feature_selected_{m}' for m in _NORM_MODES}
        metabolite_field_map = {f'pca_merged_{m}': f'umap_{m}_metabolites' for m in _NORM_MODES}
        norm_umap_field_map = {f'pca_merged_{m}': f'umap_{m}_norm' for m in _NORM_MODES}

        use_joint = bool(joint) and file_name is None

        def _run_joint_umap(feature_block: pd.DataFrame, target_field: str) -> None:
            if feature_block.shape[0] < 2:
                raise ValueError('UMAP requires at least 2 cells in the merged matrix')
            for ms_data in self.data.values():
                setattr(ms_data, target_field, pd.DataFrame())
            umap_full = run_umap_func(
                embeddings=feature_block,
                n_components=n_components,
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                random_state=random_state,
            )
            for fname in umap_full.index.get_level_values(0).unique():
                name = str(fname)
                ms_data = self.data.get(name)
                if ms_data is None:
                    continue
                try:
                    sub = umap_full.xs(name, level='File', drop_level=True)
                except KeyError:
                    continue
                setattr(ms_data, target_field, sub)

        if src_key == 'pca':
            target_field = pca_field_map[reduction]
            pca_result = getattr(self, reduction)
            if pca_result.is_empty():
                raise ValueError(f'No merged PCA result for {reduction!r}; please run run_pca_merged() first')
            all_embeddings = pca_result.cell_embeddings
            if use_joint:
                if all_embeddings.shape[0] < 2:
                    raise ValueError('Merged PCA has fewer than 2 cells; cannot run UMAP')
                for ms_data in self.data.values():
                    setattr(ms_data, target_field, pd.DataFrame())
                umap_full = run_umap_func(
                    embeddings=all_embeddings,
                    n_components=n_components,
                    n_neighbors=n_neighbors,
                    min_dist=min_dist,
                    random_state=random_state,
                )
                for fname in umap_full.index.get_level_values(0).unique():
                    name = str(fname)
                    ms_data = self.data.get(name)
                    if ms_data is None:
                        continue
                    try:
                        sub = umap_full.xs(name, level='File', drop_level=True)
                    except KeyError:
                        continue
                    setattr(ms_data, target_field, sub)
            else:
                for name, ms_data in self._targets(file_name=file_name).items():
                    try:
                        file_embeddings = all_embeddings.loc[name]
                    except KeyError:
                        logger.warning('File %r not found in merged PCA embeddings', name)
                        continue
                    if file_embeddings.empty or file_embeddings.shape[0] == 0:
                        logger.warning('No embeddings for file %r', name)
                        continue
                    umap_coords = run_umap_func(
                        embeddings=file_embeddings,
                        n_components=n_components,
                        n_neighbors=n_neighbors,
                        min_dist=min_dist,
                        random_state=random_state,
                    )
                    setattr(ms_data, target_field, umap_coords)
        elif src_key == 'harmony':
            target_field = harmony_umap_field_map[reduction]
            emb_attr = f'harmony_embeddings_{mode}'
            all_embeddings = getattr(self, emb_attr)
            if all_embeddings.empty or all_embeddings.shape[0] == 0 or all_embeddings.shape[1] == 0:
                raise ValueError(
                    f'No harmonized embeddings for {emb_attr!r}; please run run_harmony_merged() first'
                )
            if use_joint:
                if all_embeddings.shape[0] < 2:
                    raise ValueError('Harmony embeddings have fewer than 2 cells; cannot run UMAP')
                for ms_data in self.data.values():
                    setattr(ms_data, target_field, pd.DataFrame())
                umap_full = run_umap_func(
                    embeddings=all_embeddings,
                    n_components=n_components,
                    n_neighbors=n_neighbors,
                    min_dist=min_dist,
                    random_state=random_state,
                )
                for fname in umap_full.index.get_level_values(0).unique():
                    name = str(fname)
                    ms_data = self.data.get(name)
                    if ms_data is None:
                        continue
                    try:
                        sub = umap_full.xs(name, level='File', drop_level=True)
                    except KeyError:
                        continue
                    setattr(ms_data, target_field, sub)
            else:
                for name, ms_data in self._targets(file_name=file_name).items():
                    try:
                        file_embeddings = all_embeddings.loc[name]
                    except KeyError:
                        logger.warning('File %r not found in merged Harmony embeddings', name)
                        continue
                    if file_embeddings.empty or file_embeddings.shape[0] == 0:
                        logger.warning('No Harmony embeddings for file %r', name)
                        continue
                    umap_coords = run_umap_func(
                        embeddings=file_embeddings,
                        n_components=n_components,
                        n_neighbors=n_neighbors,
                        min_dist=min_dist,
                        random_state=random_state,
                    )
                    setattr(ms_data, target_field, umap_coords)
        elif src_key == 'scaled_matrix':
            target_field = metabolite_field_map[reduction]
            merged_attr = merged_scaled_attr[reduction]
            merged = getattr(self, merged_attr)
            if merged.empty or merged.shape[0] == 0 or merged.shape[1] == 0:
                raise ValueError(
                    f'No merged matrix for {merged_attr!r}; please run merge_scaled_data() or scale_merged_norm() first'
                )
            feature_block = merged.select_dtypes(include=[np.number])
            if feature_block.shape[1] < 2:
                raise ValueError(
                    f'{merged_attr!r} needs at least 2 numeric metabolite columns for UMAP; got {feature_block.shape[1]}'
                )
            if use_joint:
                _run_joint_umap(feature_block, target_field)
            else:
                for name, ms_data in self._targets(file_name=file_name).items():
                    try:
                        file_block = feature_block.loc[name]
                    except KeyError:
                        logger.warning('File %r not found in merged scaled matrix', name)
                        continue
                    if file_block.empty or file_block.shape[0] == 0:
                        logger.warning('No rows for file %r in merged scaled matrix', name)
                        continue
                    umap_coords = run_umap_func(
                        embeddings=file_block,
                        n_components=n_components,
                        n_neighbors=n_neighbors,
                        min_dist=min_dist,
                        random_state=random_state,
                    )
                    setattr(ms_data, target_field, umap_coords)
        elif src_key == 'norm_matrix':
            target_field = norm_umap_field_map[reduction]
            merged_attr = merged_norm_attr[reduction]
            merged = getattr(self, merged_attr)
            if merged.empty or merged.shape[0] == 0 or merged.shape[1] == 0:
                raise ValueError(
                    f'No merged matrix for {merged_attr!r}; please run merge_norm_data() for the matching mode first'
                )
            feature_block = merged.select_dtypes(include=[np.number])
            if feature_block.shape[1] < 2:
                raise ValueError(
                    f'{merged_attr!r} needs at least 2 numeric metabolite columns for UMAP; got {feature_block.shape[1]}'
                )
            if use_joint:
                _run_joint_umap(feature_block, target_field)
            else:
                for name, ms_data in self._targets(file_name=file_name).items():
                    try:
                        file_block = feature_block.loc[name]
                    except KeyError:
                        logger.warning('File %r not found in merged normalized matrix', name)
                        continue
                    if file_block.empty or file_block.shape[0] == 0:
                        logger.warning('No rows for file %r in merged normalized matrix', name)
                        continue
                    umap_coords = run_umap_func(
                        embeddings=file_block,
                        n_components=n_components,
                        n_neighbors=n_neighbors,
                        min_dist=min_dist,
                        random_state=random_state,
                    )
                    setattr(ms_data, target_field, umap_coords)
        else:
            target_field = metabolite_field_map[reduction]
            merged_attr = merged_selected_attr[reduction]
            merged = getattr(self, merged_attr)
            if merged.empty or merged.shape[0] == 0 or merged.shape[1] == 0:
                raise ValueError(
                    f'No merged matrix for {merged_attr!r}; please run select_features_merged() first'
                )
            feature_block = merged.select_dtypes(include=[np.number])
            if feature_block.shape[1] < 2:
                raise ValueError(
                    f'{merged_attr!r} needs at least 2 numeric metabolite columns for UMAP; got {feature_block.shape[1]}'
                )
            if use_joint:
                _run_joint_umap(feature_block, target_field)
            else:
                for name, ms_data in self._targets(file_name=file_name).items():
                    try:
                        file_block = feature_block.loc[name]
                    except KeyError:
                        logger.warning('File %r not found in merged selected matrix', name)
                        continue
                    if file_block.empty or file_block.shape[0] == 0:
                        logger.warning('No rows for file %r in merged selected matrix', name)
                        continue
                    umap_coords = run_umap_func(
                        embeddings=file_block,
                        n_components=n_components,
                        n_neighbors=n_neighbors,
                        min_dist=min_dist,
                        random_state=random_state,
                    )
                    setattr(ms_data, target_field, umap_coords)

        logger.info(
            'RunUMAP finished for %s (embedding_source=%s, joint=%s, n_components=%s, n_neighbors=%s, min_dist=%s).',
            reduction,
            src_key,
            use_joint if file_name is None else False,
            n_components,
            n_neighbors,
            min_dist,
        )

    def find_neighbors(
        self,
        reduction: str = "pca_merged_tic",
        embedding_source: str = "pca",
        n_neighbors: int = 15,
        metric: str = "euclidean",
        random_state: int = 0,
        graph_method: str = "snn",
        prune_snn: float = 1.0 / 15.0,
        snn_mutual: bool = False,
        max_cell_nonfinite_ratio: float = 0.2,
        max_feature_nonfinite_ratio: float = 0.5,
        impute_strategy: str = "median",
    ) -> None:
        """Seurat-like FindNeighbors for one of: norm_matrix / scaled_matrix / pca.

        Args:
            graph_method: 'snn' (default, Seurat-like) or 'distance' (legacy).
            prune_snn: SNN Jaccard edge prune threshold; larger means sparser graph.
            snn_mutual: Keep only mutual-kNN pairs when building SNN edges.
            max_cell_nonfinite_ratio: QC threshold for non-finite ratio per cell.
            max_feature_nonfinite_ratio: QC threshold for non-finite ratio per feature.
            impute_strategy: Column-wise non-finite imputation strategy, 'median' or 'mean'.
        """
        features, route = self._select_feature_block(reduction=reduction, embedding_source=embedding_source)
        key = f"{reduction}:{route}"
        self.neighbors[key] = build_knn_graph(
            features=features,
            n_neighbors=int(n_neighbors),
            metric=str(metric),
            random_state=int(random_state),
            graph_method=str(graph_method),
            prune_snn=float(prune_snn),
            snn_mutual=bool(snn_mutual),
            max_cell_nonfinite_ratio=float(max_cell_nonfinite_ratio),
            max_feature_nonfinite_ratio=float(max_feature_nonfinite_ratio),
            impute_strategy=str(impute_strategy),
        )
        logger.info(
            "FindNeighbors finished for %s (n_neighbors=%s, metric=%s, graph_method=%s, prune_snn=%s).",
            key,
            n_neighbors,
            metric,
            graph_method,
            prune_snn,
        )

    def find_clusters(
        self,
        reduction: str = "pca_merged_tic",
        embedding_source: str = "pca",
        resolution: float = 1.0,
        random_state: int = 0,
        method: str = "louvain",
        denoise_passes: int = 0,
        min_cluster_size: int | None = None,
    ) -> None:
        """Seurat-like FindClusters; writes cluster labels into self.obs."""
        features, route = self._select_feature_block(reduction=reduction, embedding_source=embedding_source)
        key = f"{reduction}:{route}"
        if key not in self.neighbors:
            self.find_neighbors(
                reduction=reduction,
                embedding_source=embedding_source,
                n_neighbors=15,
                metric="euclidean",
                random_state=random_state,
            )

        algo = str(method).strip().lower()
        if algo != "louvain":
            raise ValueError("method currently supports: 'louvain'")
        if int(denoise_passes) != 0 or min_cluster_size is not None:
            logger.warning(
                "denoise_passes/min_cluster_size are ignored in true Louvain mode; "
                "post-clustering relabeling has been removed."
            )

        labels = louvain_clusters(
            neighbor_graph=self.neighbors[key],
            resolution=float(resolution),
            random_state=int(random_state),
        )

        obs = self._ensure_obs_index(features.index)
        mode = _require_reduction_mode(reduction)
        col = f"cluster_{route}_{mode}"
        if len(labels) != obs.shape[0]:
            raise ValueError(f"Cluster labels length mismatch: got {len(labels)}, expected {obs.shape[0]}")
        obs[col] = pd.Series(labels, index=obs.index).astype("int64").astype(str)
        logger.info("FindClusters finished for %s → obs[%s] (resolution=%s).", key, col, resolution)

    @staticmethod
    def _normalize_embedding_source_key(embedding_source: str) -> str:
        src_key = str(embedding_source).strip().lower().replace("-", "_")
        if src_key in {"pca", "pc"}:
            return "pca"
        if src_key in {"scaled_matrix", "merged_scaled", "metabolites", "full"}:
            return "scaled_matrix"
        if src_key in {"norm_matrix", "norm", "normalized_only", "normalized"}:
            return "norm_matrix"
        if src_key in {"harmony", "harmony_pca", "pca_harmony"}:
            return "harmony"
        if src_key in {"feature_selected", "selected", "x_feature_selected", "x_selected"}:
            return "feature_selected"
        raise ValueError(
            "embedding_source must be one of: 'pca', 'scaled_matrix', 'norm_matrix', "
            "'harmony', 'feature_selected'"
        )

    def cluster_column_for_embedding(self, reduction: str, embedding_source: str) -> str:
        """obs column produced by ``find_clusters`` for the given reduction/source."""
        mode = _require_reduction_mode(reduction)
        route_map = {
            "pca": "pca",
            "scaled_matrix": "metabolites",
            "norm_matrix": "norm",
            "harmony": "harmony",
            "feature_selected": "feature_selected",
        }
        sk = self._normalize_embedding_source_key(embedding_source)
        return f"cluster_{route_map[sk]}_{mode}"

    def umap_data_type_for_embedding(self, reduction: str, embedding_source: str) -> str:
        """``data_type`` string for ``save_umap_plot`` / UMAP coords (matches ``run_umap``)."""
        mode = _require_reduction_mode(reduction)
        sk = self._normalize_embedding_source_key(embedding_source)
        if sk == "pca":
            return f"umap_{mode}"
        if sk == "harmony":
            return f"umap_{mode}_harmony"
        if sk == "scaled_matrix":
            return f"umap_{mode}_metabolites"
        if sk == "norm_matrix":
            return f"umap_{mode}_norm"
        return f"umap_{mode}_metabolites"

    def _merged_expression_for_markers(self, marker_layer: str, reduction: str) -> pd.DataFrame:
        layer = str(marker_layer).strip().lower()
        if layer not in {"norm", "scaled"}:
            raise ValueError("marker_layer must be 'norm' or 'scaled'")
        mode = _require_reduction_mode(reduction)
        attr = f"merged_norm_{mode}" if layer == "norm" else f"merged_scaled_{mode}"
        mat = getattr(self, attr)
        if mat.empty or mat.shape[0] == 0 or mat.shape[1] == 0:
            raise ValueError(
                f"No merged matrix for {attr!r}; run merge_norm_data() / merge_scaled_data() or scale_merged_norm() "
                "as appropriate for this track."
            )
        return mat.select_dtypes(include=[np.number])

    @staticmethod
    def _detection_pct_per_feature(cells: pd.DataFrame) -> pd.Series:
        """Fraction of cells with strictly positive finite values (per metabolite column)."""
        if cells.shape[1] == 0:
            return pd.Series(dtype=float)
        arr = cells.to_numpy(dtype=float)
        finite = np.isfinite(arr)
        detected = (arr > 0) & finite
        denom = finite.sum(axis=0)
        num = detected.sum(axis=0)
        pct = np.where(denom > 0, num / denom, 0.0)
        return pd.Series(pct, index=cells.columns)

    def _combine_umap_embedding(self, data_type: str) -> pd.DataFrame:
        if data_type not in _umap_data_types():
            raise ValueError(f"unsupported UMAP data_type {data_type!r}")
        frames: list[pd.DataFrame] = []
        names: list[str] = []
        for name, ms_data in self.data.items():
            umap_coords = getattr(ms_data, data_type)
            if umap_coords is not None and not umap_coords.empty:
                frames.append(umap_coords)
                names.append(str(name))
        if not frames:
            raise ValueError(f"No UMAP results for {data_type!r}; run run_umap() first")
        return pd.concat(frames, keys=names, names=["File", "Cell"])

    def find_markers(
        self,
        ident: str,
        reduction: str = "pca_merged_tic",
        embedding_source: str = "pca",
        ident_2: str | None = None,
        cluster_col: str | None = None,
        test: str = "wilcoxon",
        marker_layer: str = "norm",
        min_pct: float = 0.0,
        logfc_threshold: float = 0.0,
        only_pos: bool = False,
        pseudo_count: float | None = None,
    ) -> pd.DataFrame:
        """Seurat-like FindMarkers: one cluster vs rest (or vs ``ident_2``) on merged expression.

        Default ``marker_layer='norm'`` uses ``merged_norm_tic`` / ``merged_norm_anchor`` (aligned with
        Seurat ``slot='data'``), independent of whether clusters were built from PCA or scaled space.
        """
        if cluster_col is None:
            cluster_col = self.cluster_column_for_embedding(reduction, embedding_source)
        obs = self.obs.reindex(self._merged_expression_for_markers(marker_layer, reduction).index)
        if obs.empty or cluster_col not in obs.columns:
            raise ValueError(f"obs column {cluster_col!r} missing; run find_clusters() for this embedding first")
        expr = self._merged_expression_for_markers(marker_layer, reduction)
        labels = obs[cluster_col].astype(str)
        mask_id = labels == str(ident)
        if ident_2 is None:
            mask_other = (labels != str(ident)) & labels.notna() & (labels != "nan")
        else:
            mask_other = labels == str(ident_2)
        n1 = int(mask_id.sum())
        n2 = int(mask_other.sum())
        if n1 == 0 or n2 == 0:
            raise ValueError(f"Empty group for ident={ident!r} (n={n1}) vs other (n={n2}).")
        g1 = expr.loc[mask_id]
        g2 = expr.loc[mask_other]
        de = differential_test(g1, g2, test=str(test).lower(), pseudo_count=pseudo_count)
        de = de.set_index("feature")
        de["pct.1"] = self._detection_pct_per_feature(g1)
        de["pct.2"] = self._detection_pct_per_feature(g2)
        de = de.reset_index()
        if min_pct > 0:
            keep = (de["pct.1"] >= float(min_pct)) | (de["pct.2"] >= float(min_pct))
            de = de.loc[keep]
        if float(logfc_threshold) > 0:
            de = de.loc[de["log2FC"].abs() >= float(logfc_threshold)]
        if only_pos:
            de = de.loc[de["log2FC"] > 0]
        de.insert(0, "cluster", str(ident))
        return de

    def find_all_markers(
        self,
        reduction: str = "pca_merged_tic",
        embedding_source: str = "pca",
        cluster_col: str | None = None,
        test: str = "wilcoxon",
        marker_layer: str = "norm",
        min_pct: float = 0.0,
        logfc_threshold: float = 0.0,
        only_pos: bool = False,
        pseudo_count: float | None = None,
    ) -> pd.DataFrame:
        """Seurat-like FindAllMarkers (each cluster vs all other cells)."""
        if cluster_col is None:
            cluster_col = self.cluster_column_for_embedding(reduction, embedding_source)
        obs = self.obs.reindex(self._merged_expression_for_markers(marker_layer, reduction).index)
        if obs.empty or cluster_col not in obs.columns:
            raise ValueError(f"obs column {cluster_col!r} missing; run find_clusters() for this embedding first")

        expr = self._merged_expression_for_markers(marker_layer, reduction)
        labels = obs[cluster_col]
        valid = labels.notna() & ~labels.astype(str).isin({"nan", "None", ""})
        expr = expr.loc[valid]
        labels = labels.loc[valid].astype(str)

        def _sort_key(cid: str) -> tuple:
            try:
                return (0, int(cid))
            except ValueError:
                return (1, cid)

        cluster_ids = sorted(labels.unique(), key=_sort_key)
        outs: list[pd.DataFrame] = []
        for cid in cluster_ids:
            outs.append(
                self.find_markers(
                    ident=cid,
                    reduction=reduction,
                    embedding_source=embedding_source,
                    ident_2=None,
                    cluster_col=cluster_col,
                    test=test,
                    marker_layer=marker_layer,
                    min_pct=min_pct,
                    logfc_threshold=logfc_threshold,
                    only_pos=only_pos,
                    pseudo_count=pseudo_count,
                )
            )
        return pd.concat(outs, axis=0, ignore_index=True)

    def save_umap_feature_plot(
        self,
        feature: str | float,
        reduction: str = "pca_merged_tic",
        embedding_source: str = "pca",
        marker_layer: str = "norm",
        path: str | Path | None = None,
        file_name: str | None = None,
        figsize: tuple[float, float] = (8, 8),
        point_size: float = 5.0,
        alpha: float = 0.85,
        cmap: str = "viridis",
        log_color: bool = False,
        title: str | None = None,
    ) -> None:
        """FeaturePlot-style UMAP colored by metabolite intensity.

        UMAP axes match ``run_umap(..., embedding_source=…)``; coloring uses ``merged_norm_*`` or
        ``merged_scaled_*`` according to ``marker_layer`` (default ``norm``).
        """
        data_type = self.umap_data_type_for_embedding(reduction, embedding_source)
        expr_full = self._merged_expression_for_markers(marker_layer, reduction)

        key = None
        if feature in expr_full.columns:
            key = feature
        else:
            feat_float = float(feature) if isinstance(feature, str) else float(feature)
            for col in expr_full.columns:
                try:
                    if np.isclose(float(col), feat_float):
                        key = col
                        break
                except (TypeError, ValueError):
                    continue
        if key is None:
            raise ValueError(f"feature {feature!r} not found in merged marker matrix columns")

        if file_name is not None:
            ms_data = self.data.get(file_name)
            if ms_data is None:
                raise ValueError(f"File {file_name!r} not found")
            embedding = getattr(ms_data, data_type)
            if embedding.empty:
                raise ValueError(f"No UMAP for {data_type!r} in {file_name!r}")
            mi = pd.MultiIndex.from_arrays(
                [np.full(embedding.shape[0], file_name, dtype=object), embedding.index.astype(object)],
                names=["File", "Cell"],
            )
            series = expr_full[key].reindex(mi)
            embedding_plot = embedding.copy()
            embedding_plot.index = mi
        else:
            embedding_plot = self._combine_umap_embedding(data_type)
            series = expr_full[key].reindex(embedding_plot.index)

        ttl = title if title is not None else f"{key} ({marker_layer})"
        save_umap_feature_plot(
            embedding_plot,
            series,
            path=path,
            figsize=figsize,
            point_size=point_size,
            alpha=alpha,
            cmap=cmap,
            title=ttl,
            xlabel=str(embedding_plot.columns[0]),
            ylabel=str(embedding_plot.columns[1]),
            log_color=log_color,
        )
        logger.info("Saved UMAP feature plot (%s) to %s", key, path if path is not None else "(interactive)")

    @staticmethod
    def _safe_filename_part(value: object, max_len: int = 96) -> str:
        s = str(value).strip()
        s = re.sub(r"[^\w.\-+=]", "_", s, flags=re.ASCII)
        if not s:
            s = "x"
        return s[:max_len]

    def export_marker_umap_bundle(
        self,
        reduction: str,
        embedding_source: str,
        output_roots: Path | str | list[Path | str],
        n_markers_per_cluster: int = 10,
        marker_layer: str = "norm",
        test: str = "wilcoxon",
        log_color: bool = True,
        min_pct: float = 0.0,
        logfc_threshold: float = 0.0,
        only_pos: bool = False,
        pseudo_count: float | None = None,
        point_size: float = 10.0,
    ) -> pd.DataFrame:
        """Run FindAllMarkers and export CSV + per-cluster UMAP feature PNGs under each root.

        PNG picks use only ``log2FC > 0`` (cluster-enriched vs rest), ordered by ``p_adj_BH``
        then descending ``log2FC``; ``all_markers.csv`` remains the full DE table.

        Layout per ``output_root``::

            {root}/{reduction}_{embedding_source}/all_markers.csv
            {root}/{reduction}_{embedding_source}/cluster_{id}/01_....png

        The same structure is written to every path in ``output_roots`` (e.g. stage + plot).
        """
        if int(n_markers_per_cluster) < 1:
            raise ValueError("n_markers_per_cluster must be >= 1")
        cc = self.cluster_column_for_embedding(reduction, embedding_source)
        if self.obs.empty or cc not in self.obs.columns:
            raise ValueError(f"obs column {cc!r} missing; run find_clusters() for this embedding first")

        de_tbl = self.find_all_markers(
            reduction=reduction,
            embedding_source=embedding_source,
            cluster_col=cc,
            test=test,
            marker_layer=marker_layer,
            min_pct=min_pct,
            logfc_threshold=logfc_threshold,
            only_pos=only_pos,
            pseudo_count=pseudo_count,
        )
        tag = f"{reduction}_{embedding_source}"
        if isinstance(output_roots, (str, Path)):
            roots = [Path(output_roots)]
        else:
            roots = [Path(p) for p in output_roots]

        cluster_ids = sorted(de_tbl["cluster"].astype(str).unique(), key=lambda x: (len(x), x))

        for root in roots:
            method_dir = root / tag
            method_dir.mkdir(parents=True, exist_ok=True)
            de_tbl.to_csv(method_dir / "all_markers.csv", index=False)

            for cid in cluster_ids:
                sub = de_tbl.loc[de_tbl["cluster"].astype(str) == cid].copy()
                sub = sub.loc[sub["log2FC"] > 0].copy()
                sub = sub.sort_values(by=["p_adj_BH", "log2FC"], ascending=[True, False]).head(
                    int(n_markers_per_cluster)
                )
                if sub.empty:
                    continue
                cdir = method_dir / f"cluster_{self._safe_filename_part(cid)}"
                cdir.mkdir(parents=True, exist_ok=True)
                for rank, row in enumerate(sub.itertuples(index=False), start=1):
                    feat = getattr(row, "feature")
                    padj = float(getattr(row, "p_adj_BH"))
                    lfc = float(getattr(row, "log2FC"))
                    base = f"{rank:02d}_mz{self._safe_filename_part(feat)}_padj{padj:.2e}_lfc{lfc:.4f}"
                    base = base.replace("e+", "ep").replace("e-", "en")
                    fname = self._safe_filename_part(base, max_len=200) + ".png"
                    out_png = cdir / fname
                    try:
                        self.save_umap_feature_plot(
                            feature=feat,
                            reduction=reduction,
                            embedding_source=embedding_source,
                            marker_layer=marker_layer,
                            path=out_png,
                            log_color=log_color,
                            point_size=point_size,
                            title=(
                                f"{feat} | {tag} | cluster {cid} | padj={padj:.2e} | log2FC={lfc:.3f}"
                            ),
                        )
                    except OSError as exc:
                        short = cdir / f"{rank:02d}_marker.png"
                        logger.warning("Renaming marker plot to %s (%s)", short, exc)
                        self.save_umap_feature_plot(
                            feature=feat,
                            reduction=reduction,
                            embedding_source=embedding_source,
                            marker_layer=marker_layer,
                            path=short,
                            log_color=log_color,
                            point_size=point_size,
                            title=f"{feat} | cluster {cid}",
                        )
        logger.info(
            "export_marker_umap_bundle: wrote %s clusters × up to %s features to %s root(s).",
            len(cluster_ids),
            n_markers_per_cluster,
            len(roots),
        )
        return de_tbl

    def export_umap_mz_heatmaps(
        self,
        features: str | float | list[str | float],
        reduction: str,
        embedding_source: str,
        output_roots: Path | str | list[Path | str],
        marker_layer: str = "norm",
        log_color: bool = True,
        figsize: tuple[float, float] = (8, 8),
        point_size: float = 5.0,
        alpha: float = 0.85,
        cmap: str = "viridis",
    ) -> list[Path]:
        """Export UMAP intensity heatmaps for explicit m/z values in one embedding space.

        Coordinates match ``run_umap(reduction=..., embedding_source=...)``; cell colors use
        ``merged_norm_*`` or ``merged_scaled_*`` per ``marker_layer`` (same as marker FeaturePlots).

        Layout per ``output_root``::

            {root}/{reduction}_{embedding_source}/mz_{safe_mz}.png

        The same PNGs are written to every path in ``output_roots`` (e.g. stage + plots).
        """
        if isinstance(features, (str, float, int, np.floating, np.integer)):
            feat_list: list[str | float] = [features]  # type: ignore[list-item]
        else:
            feat_list = list(features)
        if not feat_list:
            raise ValueError("features must contain at least one m/z value")

        tag = f"{reduction}_{embedding_source}"
        if isinstance(output_roots, (str, Path)):
            roots = [Path(output_roots)]
        else:
            roots = [Path(p) for p in output_roots]

        written: list[Path] = []
        for feat in feat_list:
            mz_label = self._safe_filename_part(feat, max_len=48)
            fname = f"mz_{mz_label}.png"
            title = f"m/z {feat} | {tag} | {marker_layer}"
            for root in roots:
                out_dir = root / tag
                out_dir.mkdir(parents=True, exist_ok=True)
                out_png = out_dir / fname
                self.save_umap_feature_plot(
                    feature=feat,
                    reduction=reduction,
                    embedding_source=embedding_source,
                    marker_layer=marker_layer,
                    path=out_png,
                    figsize=figsize,
                    point_size=point_size,
                    alpha=alpha,
                    cmap=cmap,
                    log_color=log_color,
                    title=title,
                )
                written.append(out_png)

        logger.info(
            "export_umap_mz_heatmaps: wrote %s feature(s) × %s root(s) under %s.",
            len(feat_list),
            len(roots),
            tag,
        )
        return written

    def merge_scaled_data(
        self,
        data_type: str = 'aligned_metabolite_mat_scaled_tic',
        file_names: list[str] | None = None,
    ) -> pd.DataFrame:
        """Merge per-file scaled matrices into one matrix (legacy path).

        For cross-file integration, prefer ``merge_norm_data`` followed by
        ``scale_merged_norm`` (global z-score on the merged norm matrix).

        Args:
            data_type: Source data type to merge.
            file_names: List of file names to merge. If None, merge all loaded files.

        Returns:
            Merged DataFrame with multi-index (file_name, cell_index).
        """
        source_field_map = {
            f'aligned_metabolite_mat_scaled_{mode}': f'merged_scaled_{mode}' for mode in _NORM_MODES
        }
        if data_type not in source_field_map:
            raise ValueError(
                "data_type must be one of: " + ", ".join(repr(k) for k in source_field_map)
            )
        target_attr = source_field_map[data_type]

        targets = self._targets(file_names=file_names)
        if not targets:
            raise ValueError('No datasets to merge')

        merged_frames: list[pd.DataFrame] = []
        cell_sources: list[dict] = []

        for name, ms_data in targets.items():
            mat = getattr(ms_data, data_type)
            if mat.empty or mat.shape[0] == 0:
                raise ValueError(
                    f'dataset {name!r} has no matrix for {data_type!r}; '
                    'please run scale_data() first'
                )
            # Create multi-index with file name as first level
            mat_with_file = mat.copy()
            mat_with_file['__file__'] = name
            mat_with_file = mat_with_file.set_index('__file__', append=True)
            mat_with_file = mat_with_file.reorder_levels(['__file__', mat.index.name or 'Scan'])
            merged_frames.append(mat_with_file)
            # Record cell sources
            for cell_idx in mat.index:
                cell_sources.append({'file': name, 'cell': cell_idx})

        merged = pd.concat(merged_frames)
        merged.index.names = ['File', 'Cell']

        cell_source_df = pd.DataFrame(cell_sources)
        setattr(self, target_attr, merged)
        self.merged_cell_source = cell_source_df
        self._ensure_obs_index(merged.index)
        mode = target_attr.removeprefix('merged_scaled_')
        setattr(self, f'merged_feature_selected_{mode}', pd.DataFrame())
        setattr(self, f'feature_selection_merged_{mode}', pd.DataFrame())
        setattr(self, f'pca_merged_{mode}', PCAResult())
        setattr(self, f'harmony_embeddings_{mode}', pd.DataFrame())
        for ms_data in self.data.values():
            setattr(ms_data, f'umap_{mode}_metabolites', pd.DataFrame())
            setattr(ms_data, f'umap_{mode}_harmony', pd.DataFrame())

        logger.info(
            'Merged %d datasets into %s (shape: %s).',
            len(targets),
            target_attr,
            merged.shape,
        )
        return merged

    def merge_norm_data(
        self,
        data_type: str = 'aligned_metabolite_mat_norm_tic',
        file_names: list[str] | None = None,
    ) -> pd.DataFrame:
        """Merge aligned + normalized (only) matrices across files — no scale_data / PCA.

        Args:
            data_type: 'aligned_metabolite_mat_norm_tic' or 'aligned_metabolite_mat_norm_anchor'.
            file_names: Datasets to merge; None merges all loaded files.

        Returns:
            Merged DataFrame with multi-index (File, Cell).
        """
        source_field_map = {
            f'aligned_metabolite_mat_norm_{mode}': f'merged_norm_{mode}' for mode in _NORM_MODES
        }
        if data_type not in source_field_map:
            raise ValueError(
                "data_type must be one of: " + ", ".join(repr(k) for k in source_field_map)
            )
        target_attr = source_field_map[data_type]

        targets = self._targets(file_names=file_names)
        if not targets:
            raise ValueError('No datasets to merge')

        merged_frames: list[pd.DataFrame] = []
        cell_sources: list[dict] = []

        for name, ms_data in targets.items():
            mat = getattr(ms_data, data_type)
            if mat.empty or mat.shape[0] == 0:
                raise ValueError(
                    f'dataset {name!r} has no matrix for {data_type!r}; '
                    'please run gen_global_metabolite_alignment() with the matching normalization mode'
                )
            mat_with_file = mat.copy()
            mat_with_file['__file__'] = name
            mat_with_file = mat_with_file.set_index('__file__', append=True)
            mat_with_file = mat_with_file.reorder_levels(['__file__', mat.index.name or 'Scan'])
            merged_frames.append(mat_with_file)
            for cell_idx in mat.index:
                cell_sources.append({'file': name, 'cell': cell_idx})

        merged = pd.concat(merged_frames)
        merged.index.names = ['File', 'Cell']

        setattr(self, target_attr, merged)
        self.merged_cell_source = pd.DataFrame(cell_sources)
        self._ensure_obs_index(merged.index)
        mode = target_attr.removeprefix('merged_norm_')
        setattr(self, f'merged_feature_selected_{mode}', pd.DataFrame())
        setattr(self, f'feature_selection_merged_{mode}', pd.DataFrame())
        umap_field = f'umap_{mode}_norm'
        for ms_data in self.data.values():
            setattr(ms_data, umap_field, pd.DataFrame())

        logger.info(
            'Merged %d datasets into %s (norm-only, shape: %s).',
            len(targets),
            target_attr,
            merged.shape,
        )
        return merged

    def run_pca_merged(
        self,
        data_type: str = 'merged_scaled_tic',
        n_components: int = 30,
        center: bool = False,
        scale: bool = False,
    ) -> None:
        """Run PCA on the merged matrix across all files.

        Args:
            data_type: Merged data type to use ('merged_scaled_tic' or 'merged_scaled_anchor').
            n_components: Number of principal components to compute.
            center: Whether to center data before PCA.
            scale: Whether to scale data before PCA.
        """
        mapping = {}
        for mode in _NORM_MODES:
            mapping[f'merged_scaled_{mode}'] = f'pca_merged_{mode}'
            mapping[f'merged_feature_selected_{mode}'] = f'pca_merged_{mode}'
        if data_type not in mapping:
            raise ValueError(
                "data_type must be one of: " + ", ".join(repr(k) for k in mapping)
            )
        target_field = mapping[data_type]
        source_mat = getattr(self, data_type)

        if source_mat.empty or source_mat.shape[0] == 0 or source_mat.shape[1] == 0:
            raise ValueError(
                f'No merged matrix for {data_type!r}; '
                'please run merge_scaled_data(), scale_merged_norm(), or select_features_merged() first'
            )

        # Remove the multi-index and run PCA on values only
        mat_for_pca = source_mat.reset_index(drop=True)
        mat_for_pca.index.name = 'CellIndex'

        payload = run_pca_matrix(
            mat_for_pca,
            n_components=n_components,
            center=center,
            scale=scale,
        )

        # Create embeddings with original multi-index
        cell_embeddings = payload['cell_embeddings'].copy()
        cell_embeddings.index = source_mat.index

        setattr(
            self,
            target_field,
            PCAResult(
                cell_embeddings=cell_embeddings,
                feature_loadings=payload['feature_loadings'],
                explained_variance=payload['explained_variance'],
                explained_variance_ratio=payload['explained_variance_ratio'],
            ),
        )
        self._ensure_obs_index(cell_embeddings.index)
        mode = target_field.removeprefix('pca_merged_')
        setattr(self, f'harmony_embeddings_{mode}', pd.DataFrame())

        logger.info(
            'RunPCA merged finished for %s (n_components=%s, center=%s, scale=%s).',
            data_type,
            n_components,
            center,
            scale,
        )

    def run_harmony_merged(
        self,
        data_type: str = 'pca_merged_tic',
        batch_keys: str | list[str] | None = None,
        group_key: str | None = None,
        group_mode: str = 'global',
        preserve_keys: str | list[str] | None = None,
        strict: bool = False,
        vars_use: str | list[str] = 'file',
        theta: float | None = None,
        lamb: float | None = None,
        sigma: float | None = None,
        tau: float | None = None,
        block_size: float | None = None,
        nclust: int | None = None,
        random_state: int = 0,
        max_iter_harmony: int = 10,
        max_iter_kmeans: int = 20,
        verbose: bool = False,
    ) -> None:
        """Run Harmony on merged PCA cell embeddings (batch correction in PC space).

        Expects prior steps: merge + norm + global scale + ``run_pca_merged`` for the same track.

        Args:
            data_type: ``pca_merged_tic`` or ``pca_merged_anchor`` (which PCA embedding to correct).
            batch_keys: Metadata column(s) used as batch variables (preferred). When empty, falls back to ``vars_use``.
            group_key: Group column used when ``group_mode='by_group'``.
            group_mode: ``global`` (one Harmony run) or ``by_group`` (run Harmony per group_key group).
            preserve_keys: Extra metadata columns that must exist and be preserved in validation context.
            strict: If True, NA values in required metadata columns raise errors; otherwise rows with NA are skipped.
            vars_use: Legacy alias for batch variables; kept for backward compatibility.
            theta/lamb/sigma/tau/block_size/nclust: Optional Harmony hyperparameters.
            random_state: RNG seed passed to harmonypy.
            max_iter_harmony: Max Harmony outer iterations.
            max_iter_kmeans: Max k-means iterations inside Harmony.
            verbose: If True, harmonypy logs progress.
        """
        target_attr = {f'pca_merged_{mode}': f'harmony_embeddings_{mode}' for mode in _NORM_MODES}
        if data_type not in target_attr:
            raise ValueError("data_type must be one of: " + ", ".join(repr(k) for k in target_attr))

        pca_result = getattr(self, data_type)
        if pca_result.is_empty():
            raise ValueError(f'No merged PCA for {data_type!r}; please run run_pca_merged() first')

        emb_all = pca_result.cell_embeddings
        emb = emb_all
        obs = self._ensure_obs_index(emb_all.index)

        def _as_col_list(value: str | list[str] | None) -> list[str]:
            if value is None:
                return []
            if isinstance(value, str):
                out = [value]
            else:
                out = [str(v) for v in list(value)]
            return [c for c in out if str(c).strip()]

        batch_cols = _as_col_list(batch_keys)
        if not batch_cols:
            batch_cols = _as_col_list(vars_use)
        if not batch_cols:
            raise ValueError('No batch keys provided. Use batch_keys (preferred) or vars_use (legacy).')

        if any(str(c).strip().lower() == 'file' for c in batch_cols):
            logger.warning(
                "Using 'file' as Harmony batch key is generally not recommended; "
                "prefer a technical batch column such as instrument/run/prep batch."
            )

        preserve_cols = _as_col_list(preserve_keys)
        mode = str(group_mode).strip().lower()
        if mode not in {'global', 'by_group'}:
            raise ValueError("group_mode must be one of: 'global', 'by_group'")

        required_cols = set(batch_cols) | set(preserve_cols)
        if mode == 'by_group':
            if group_key is None or str(group_key).strip() == '':
                raise ValueError("group_key is required when group_mode='by_group'")
            required_cols.add(str(group_key))
        missing_cols = [c for c in required_cols if c not in obs.columns]
        if missing_cols:
            raise ValueError(f'obs is missing required metadata columns for Harmony: {missing_cols}')

        obs_use = obs.copy()
        if required_cols:
            na_mask = obs_use[list(required_cols)].isna().any(axis=1)
            if bool(na_mask.any()):
                n_bad = int(na_mask.sum())
                if strict:
                    raise ValueError(
                        f'Harmony metadata contains NA in required columns {sorted(required_cols)} '
                        f'for {n_bad} cell(s)'
                    )
                logger.warning(
                    'Dropping %s cell(s) with NA in Harmony required metadata columns: %s',
                    n_bad,
                    sorted(required_cols),
                )
                emb = emb.loc[~na_mask]
                obs_use = obs_use.loc[~na_mask]
                if emb.shape[0] < 2:
                    raise ValueError('Not enough cells remain for Harmony after filtering invalid metadata rows')

        if mode == 'global':
            harmonized_subset = run_harmony_embeddings(
                emb,
                obs_use,
                vars_use=batch_cols,
                theta=theta,
                lamb=lamb,
                sigma=sigma,
                tau=tau,
                block_size=block_size,
                nclust=nclust,
                random_state=random_state,
                max_iter_harmony=max_iter_harmony,
                max_iter_kmeans=max_iter_kmeans,
                verbose=verbose,
            )
            harmonized = emb_all.copy()
            harmonized.loc[harmonized_subset.index, :] = harmonized_subset
        else:
            group_col = str(group_key)
            harmonized = emb_all.copy()
            group_series = obs_use[group_col]
            for grp, grp_idx in group_series.groupby(group_series).groups.items():
                grp_index = pd.Index(grp_idx)
                emb_grp = emb.loc[grp_index]
                obs_grp = obs_use.loc[grp_index]
                if emb_grp.shape[0] < 2:
                    logger.warning(
                        "Skipping Harmony for group %r (%s): fewer than 2 cells; keeping original PCA embeddings.",
                        grp,
                        group_col,
                    )
                    continue
                batch_levels = obs_grp[batch_cols].drop_duplicates().shape[0]
                if int(batch_levels) < 2:
                    logger.warning(
                        "Skipping Harmony for group %r (%s): requires >=2 batches from %s, got %s; "
                        'keeping original PCA embeddings.',
                        grp,
                        group_col,
                        batch_cols,
                        batch_levels,
                    )
                    continue
                harmonized_grp = run_harmony_embeddings(
                    emb_grp,
                    obs_grp,
                    vars_use=batch_cols,
                    theta=theta,
                    lamb=lamb,
                    sigma=sigma,
                    tau=tau,
                    block_size=block_size,
                    nclust=nclust,
                    random_state=random_state,
                    max_iter_harmony=max_iter_harmony,
                    max_iter_kmeans=max_iter_kmeans,
                    verbose=verbose,
                )
                harmonized.loc[harmonized_grp.index, :] = harmonized_grp
            harmonized = harmonized.reindex(emb_all.index)

        setattr(self, target_attr[data_type], harmonized)

        mode = data_type.removeprefix('pca_merged_')
        harmony_umap = f'umap_{mode}_harmony'
        for ms_data in self.data.values():
            setattr(ms_data, harmony_umap, pd.DataFrame())

        logger.info('RunHarmony merged finished for %s → %s.', data_type, target_attr[data_type])

    def summary(self) -> pd.DataFrame:
        rows = [
            {
                'name': name,
                'raw_rows': int(ms_data.raw.shape[0]),
                'consensus_rows': int(ms_data.consensus.shape[0]),
                'consensus_features': int(ms_data.consensus_mz.size),
                'mat_scans': int(ms_data.mat.shape[0]),
                'mat_features': int(ms_data.mat.shape[1]),
                'detected_cells': int(ms_data.cell_events.shape[0]),
                'screen_features': int(ms_data.metabolite_screen.shape[0]),
                'kept_metabolites': int(ms_data.metabolite_mz.size),
                'aligned_features': int(ms_data.aligned_metabolite_mat.shape[1]),
                'offset': ms_data.offset,
            }
            for name, ms_data in self.data.items()
        ]
        return pd.DataFrame(rows)

    def save(self, data_type: str = 'mat', path: str | None = None, file_name: str | None = None) -> None:
        allowed = {
            'raw',
            'consensus',
            'mat',
            'cell_events',
            'metabolite_screen',
            'metabolite_mat',
            'aligned_metabolite_map',
            'aligned_metabolite_mat',
            *{f'aligned_metabolite_mat_norm_{mode}' for mode in _NORM_MODES},
            *{f'aligned_metabolite_mat_scaled_{mode}' for mode in _NORM_MODES},
            *_umap_data_types(),
        }
        if data_type not in allowed:
            raise ValueError(f"data_type must be one of: {', '.join(sorted(allowed))}")

        out_dir = Path(path) if path is not None else Path(self._dir or '.') / 'Process'
        out_dir.mkdir(parents=True, exist_ok=True)

        for name, ms_data in self._targets(file_name=file_name).items():
            if data_type in _umap_data_types():
                umap_coords = getattr(ms_data, data_type)
                if umap_coords.empty:
                    raise ValueError(f'dataset {name!r} has no UMAP result for {data_type!r}; please run run_umap() first')
                umap_coords.to_csv(out_dir / f'{name}_{data_type}.csv')
                continue

            getattr(ms_data, data_type).to_csv(out_dir / f'{name}_{data_type}.csv')
        logger.info('Saved %s to %s', data_type, out_dir)

    def save_global(self, data_type: str = 'global_metabolites', path: str | None = None) -> None:
        allowed = {
            'global_metabolites',
            'global_alignment_detail',
            'ratio_curve',
            'ratio_selection',
            'pca_curve',
            'pca_selection',
        }
        if data_type not in allowed:
            raise ValueError(
                'data_type must be one of: global_metabolites, global_alignment_detail, ratio_curve, ratio_selection, pca_curve, pca_selection'
            )

        out_dir = Path(path) if path is not None else Path(self._dir or '.') / 'Process'
        out_dir.mkdir(parents=True, exist_ok=True)
        getattr(self, data_type).to_csv(out_dir / f'{data_type}.csv', index=False)
        logger.info('Saved %s to %s', data_type, out_dir)

    def save_ratio_curve_plot(self, path: str | None = None) -> None:
        out_path = Path(path) if path is not None else Path(self._dir or '.') / 'Process' / 'ratio_curve.png'
        save_min_ratio_curve_plot(
            ratio_curve=self.ratio_curve,
            ratio_selection=self.ratio_selection,
            path=out_path,
        )
        logger.info('Saved ratio curve plot to %s', out_path)

    def save_pca_curve_plot(self, path: str | None = None) -> None:
        out_path = Path(path) if path is not None else Path(self._dir or '.') / 'Process' / 'pca_curve.png'
        save_pca_loading_curve_plot(
            pca_curve=self.pca_curve,
            pca_selection=self.pca_selection,
            path=out_path,
        )
        logger.info('Saved PCA curve plot to %s', out_path)

    def save_pca_plot(
        self,
        data_type: str = 'pca_merged_tic',
        components: tuple[int, int] = (1, 2),
        color_by: str | None = None,
        path: str | None = None,
        figsize: tuple[float, float] = (8, 8),
        point_size: float = 5.0,
        alpha: float = 0.6,
        file_name: str | None = None,
    ) -> None:
        """Save PCA embedding plot as PNG (DimPlot-like).

        Args:
            data_type: 'pca_merged_tic' or 'pca_merged_anchor'.
            components: Which PC components to plot (1-based indexing).
            color_by: Coloring strategy - None, 'file', 'cluster', or metadata column name.
            path: Output file path. If None, uses default location.
            figsize: Figure size (width, height) in inches.
            point_size: Scatter point size.
            alpha: Point transparency (0-1).
            file_name: Specific file to plot. If None, plot all cells.
        """
        if data_type not in _pca_reductions():
            raise ValueError("data_type must be one of: " + ", ".join(repr(k) for k in _pca_reductions()))

        pca_result = getattr(self, data_type)
        if pca_result.is_empty():
            raise ValueError(f'No merged PCA result for {data_type!r}; please run run_pca_merged() first')

        # Get embeddings and select components
        embeddings_all = pca_result.cell_embeddings.copy()
        pc_labels = [f'PC{components[0]}', f'PC{components[1]}']

        if not all(col in embeddings_all.columns for col in pc_labels):
            available = list(embeddings_all.columns)
            raise ValueError(f'Requested components {pc_labels} not available. Available: {available}')

        embedding = embeddings_all[pc_labels]

        # Filter by file if specified
        if file_name is not None:
            try:
                file_embedding = embedding.loc[file_name]
                embedding = file_embedding.copy()
            except KeyError:
                raise ValueError(f'File {file_name!r} not found in merged PCA embeddings')

        # Prepare metadata for coloring
        metadata = None
        if color_by == 'file' and file_name is None:
            # Extract file labels from multi-index
            metadata = pd.DataFrame(index=embedding.index)
            metadata['file'] = embedding.index.get_level_values(0)
        elif color_by == 'file':
            # When plotting single file, can't color by file
            pass

        # Determine output path
        out_path = Path(path) if path is not None else (
            Path(self._dir or '.') / 'Process' / f'{data_type}_PC{components[0]}_PC{components[1]}.png'
        )

        save_embedding_plot(
            embedding=embedding,
            metadata=metadata,
            color_by=color_by,
            path=out_path,
            figsize=figsize,
            point_size=point_size,
            alpha=alpha,
            title=f'PCA: PC{components[0]} vs PC{components[1]}',
            xlabel=f'PC{components[0]}',
            ylabel=f'PC{components[1]}',
        )
        logger.info('Saved PCA plot to %s', out_path)

    def save_umap_plot(
        self,
        data_type: str = 'umap_tic',
        color_by: str | None = None,
        path: str | None = None,
        figsize: tuple[float, float] = (8, 8),
        point_size: float = 5.0,
        alpha: float = 0.6,
        file_name: str | None = None,
    ) -> None:
        """Save UMAP embedding plot as PNG (DimPlot-like).

        Args:
            data_type: umap_tic / umap_anchor / umap_*_metabolites / umap_*_norm (see run_umap).
            color_by: Coloring strategy - None, 'file', 'cluster', or metadata column name.
            path: Output file path. If None, uses default location.
            figsize: Figure size (width, height) in inches.
            point_size: Scatter point size.
            alpha: Point transparency (0-1).
            file_name: Specific file to plot. If None, plot all files.
        """
        if data_type not in _umap_data_types():
            raise ValueError(
                "data_type must be one of: " + ", ".join(repr(k) for k in sorted(_umap_data_types()))
            )

        # Determine output path
        out_path = Path(path) if path is not None else (
            Path(self._dir or '.') / 'Process' / f'{data_type}.png'
        )

        def _cluster_col_for_data_type(dt: str) -> str:
            return _cluster_col_for_umap(dt, self.obs)

        if file_name is not None:
            # Plot specific file
            ms_data = self.data.get(file_name)
            if ms_data is None:
                raise ValueError(f'File {file_name!r} not found')
            embedding = getattr(ms_data, data_type)
            if embedding.empty:
                raise ValueError(f'No UMAP result for {data_type!r} in file {file_name!r}; please run run_umap() first')

            # For single file, can't color by file
            metadata = None
            effective_color_by = None if color_by == 'file' else color_by
            if color_by == 'cluster':
                cluster_col = _cluster_col_for_data_type(data_type)
                if not self.obs.empty and cluster_col in self.obs.columns:
                    try:
                        meta = self.obs.xs(file_name, level='File', drop_level=True)
                        meta = meta.reindex(embedding.index)
                        metadata = meta[[cluster_col]].rename(columns={cluster_col: 'cluster'})
                    except Exception:
                        metadata = None

            out_path = Path(path) if path is not None else (
                Path(self._dir or '.') / 'Process' / f'{file_name}_{data_type}.png'
            )
        else:
            # Plot all files - need to combine
            frames = []
            frame_names = []
            for name, ms_data in self.data.items():
                umap_coords = getattr(ms_data, data_type)
                if not umap_coords.empty:
                    frames.append(umap_coords)
                    frame_names.append(name)

            if not frames:
                raise ValueError(f'No UMAP results found for {data_type!r}; please run run_umap() first')

            # Keep a stable MultiIndex (File, Cell) so obs can align reliably.
            embedding = pd.concat(frames, keys=frame_names, names=['File', 'Cell'])

            # Create metadata for coloring
            metadata = pd.DataFrame(index=embedding.index)
            metadata['file'] = embedding.index.get_level_values('File').astype(str)
            effective_color_by = color_by
            if color_by == 'cluster':
                cluster_col = _cluster_col_for_data_type(data_type)
                if self.obs.empty or cluster_col not in self.obs.columns:
                    raise ValueError(
                        f'No cluster column {cluster_col!r} in obs; please run find_clusters() for this route first'
                    )
                meta = self.obs.reindex(embedding.index)
                metadata['cluster'] = meta[cluster_col].astype(str)

        save_embedding_plot(
            embedding=embedding,
            metadata=metadata,
            color_by=effective_color_by,
            path=out_path,
            figsize=figsize,
            point_size=point_size,
            alpha=alpha,
            title='UMAP Visualization',
            xlabel='UMAP_1',
            ylabel='UMAP_2',
        )
        logger.info('Saved UMAP plot to %s', out_path)

    def save_merged_matrix(
        self,
        data_type: str = 'merged_scaled_tic',
        path: str | None = None,
    ) -> None:
        """Save merged matrix for traceability (full or selected)."""
        allowed = {
            *[f'merged_norm_{mode}' for mode in _NORM_MODES],
            *[f'merged_scaled_{mode}' for mode in _NORM_MODES],
            *[f'merged_feature_selected_{mode}' for mode in _NORM_MODES],
        }
        if data_type not in allowed:
            raise ValueError(f"data_type must be one of: {', '.join(sorted(allowed))}")

        matrix = getattr(self, data_type)
        if matrix.empty or matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise ValueError(f'No merged matrix for {data_type!r}')

        out_dir = Path(path) if path is not None else Path(self._dir or '.') / 'Process'
        out_dir.mkdir(parents=True, exist_ok=True)
        matrix.to_csv(out_dir / f'{data_type}.csv')
        logger.info('Saved %s to %s', data_type, out_dir)

    def save_merged_pca(
        self,
        data_type: str = 'pca_merged_tic',
        path: str | None = None,
    ) -> None:
        """Save merged PCA results (cross-file PCA).

        Args:
            data_type: 'pca_merged_tic' or 'pca_merged_anchor'.
            path: Output directory path.
        """
        if data_type not in _pca_reductions():
            raise ValueError("data_type must be one of: " + ", ".join(repr(k) for k in _pca_reductions()))

        pca_result = getattr(self, data_type)
        if pca_result.is_empty():
            raise ValueError(f'No merged PCA result for {data_type!r}; please run run_pca_merged() first')

        out_dir = Path(path) if path is not None else Path(self._dir or '.') / 'Process'
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save cell embeddings with File/Cell multi-index
        pca_result.cell_embeddings.to_csv(out_dir / f'{data_type}_cell_embeddings.csv')
        # Save feature loadings
        pca_result.feature_loadings.to_csv(out_dir / f'{data_type}_feature_loadings.csv')
        # Save variance information
        variance = pd.DataFrame(
            {
                'explained_variance': pca_result.explained_variance,
                'explained_variance_ratio': pca_result.explained_variance_ratio,
            },
            index=[f'PC{i + 1}' for i in range(pca_result.explained_variance.size)],
        )
        variance.index.name = 'PC'
        variance.to_csv(out_dir / f'{data_type}_variance.csv')

        # Also save cell source mapping
        if not self.merged_cell_source.empty:
            self.merged_cell_source.to_csv(out_dir / f'{data_type}_cell_source.csv', index=False)

        logger.info('Saved %s to %s', data_type, out_dir)

    def save_harmony_embeddings(
        self,
        data_type: str = 'harmony_embeddings_tic',
        path: str | None = None,
    ) -> None:
        """Save merged Harmony-corrected PC embeddings (same index as merged PCA)."""
        allowed = {f'harmony_embeddings_{mode}' for mode in _NORM_MODES}
        if data_type not in allowed:
            raise ValueError(f"data_type must be one of: {', '.join(sorted(allowed))}")

        emb = getattr(self, data_type)
        if emb.empty or emb.shape[0] == 0 or emb.shape[1] == 0:
            raise ValueError(f'No Harmony embeddings for {data_type!r}; please run run_harmony_merged() first')

        out_dir = Path(path) if path is not None else Path(self._dir or '.') / 'Process'
        out_dir.mkdir(parents=True, exist_ok=True)
        emb.to_csv(out_dir / f'{data_type}.csv')
        if not self.merged_cell_source.empty:
            self.merged_cell_source.to_csv(out_dir / f'{data_type}_cell_source.csv', index=False)
        logger.info('Saved %s to %s', data_type, out_dir)

    def get_mat_dict(self) -> dict[str, pd.DataFrame]:
        return {name: ms_data.mat.copy() for name, ms_data in self.data.items()}

    def get_consensus_dict(self) -> dict[str, pd.DataFrame]:
        return {name: ms_data.consensus.copy() for name, ms_data in self.data.items()}

    def get_consensus_mz_dict(self) -> dict[str, list[float]]:
        return {name: ms_data.consensus_mz.tolist() for name, ms_data in self.data.items()}

    def get_cell_events_dict(self) -> dict[str, pd.DataFrame]:
        return {name: ms_data.cell_events.copy() for name, ms_data in self.data.items()}

    def get_metabolite_screen_dict(self) -> dict[str, pd.DataFrame]:
        return {name: ms_data.metabolite_screen.copy() for name, ms_data in self.data.items()}

    def get_metabolite_mat_dict(self) -> dict[str, pd.DataFrame]:
        return {name: ms_data.metabolite_mat.copy() for name, ms_data in self.data.items()}

    def get_aligned_metabolite_map_dict(self) -> dict[str, pd.DataFrame]:
        return {name: ms_data.aligned_metabolite_map.copy() for name, ms_data in self.data.items()}

    def get_aligned_metabolite_mat_dict(self) -> dict[str, pd.DataFrame]:
        return {name: ms_data.aligned_metabolite_mat.copy() for name, ms_data in self.data.items()}

    def get_aligned_metabolite_mat_scaled_tic_dict(self) -> dict[str, pd.DataFrame]:
        return {name: ms_data.aligned_metabolite_mat_scaled_tic.copy() for name, ms_data in self.data.items()}

    def get_aligned_metabolite_mat_scaled_anchor_dict(self) -> dict[str, pd.DataFrame]:
        return {name: ms_data.aligned_metabolite_mat_scaled_anchor.copy() for name, ms_data in self.data.items()}

    def get_umap_tic_dict(self) -> dict[str, pd.DataFrame]:
        """Get UMAP TIC coordinates for all files."""
        return {name: ms_data.umap_tic.copy() for name, ms_data in self.data.items()}

    def get_umap_anchor_dict(self) -> dict[str, pd.DataFrame]:
        """Get UMAP anchor coordinates for all files."""
        return {name: ms_data.umap_anchor.copy() for name, ms_data in self.data.items()}

    def get_umap_tic_metabolites_dict(self) -> dict[str, pd.DataFrame]:
        """Get UMAP (full scaled matrix) TIC track coordinates for all files."""
        return {name: ms_data.umap_tic_metabolites.copy() for name, ms_data in self.data.items()}

    def get_umap_anchor_metabolites_dict(self) -> dict[str, pd.DataFrame]:
        """Get UMAP (full scaled matrix) anchor track coordinates for all files."""
        return {name: ms_data.umap_anchor_metabolites.copy() for name, ms_data in self.data.items()}

    def get_umap_tic_norm_dict(self) -> dict[str, pd.DataFrame]:
        """Get UMAP (merged norm-only matrix) TIC track coordinates for all files."""
        return {name: ms_data.umap_tic_norm.copy() for name, ms_data in self.data.items()}

    def get_umap_anchor_norm_dict(self) -> dict[str, pd.DataFrame]:
        """Get UMAP (merged norm-only matrix) anchor track coordinates for all files."""
        return {name: ms_data.umap_anchor_norm.copy() for name, ms_data in self.data.items()}

    def get_umap_gmean_norm_dict(self) -> dict[str, pd.DataFrame]:
        """Get UMAP (merged norm-only matrix) geometric-mean track coordinates for all files."""
        return {name: ms_data.umap_gmean_norm.copy() for name, ms_data in self.data.items()}

    def get_merged_norm_tic(self) -> pd.DataFrame:
        return self.merged_norm_tic.copy()

    def get_merged_norm_anchor(self) -> pd.DataFrame:
        return self.merged_norm_anchor.copy()

    def get_merged_norm_gmean(self) -> pd.DataFrame:
        return self.merged_norm_gmean.copy()

    def get_merged_pca_tic(self) -> dict[str, pd.DataFrame | np.ndarray]:
        """Get merged TIC PCA results (cross-file PCA)."""
        return self.pca_merged_tic.to_dict()

    def get_merged_pca_anchor(self) -> dict[str, pd.DataFrame | np.ndarray]:
        """Get merged anchor PCA results (cross-file PCA)."""
        return self.pca_merged_anchor.to_dict()

    def get_merged_scaled_tic(self) -> pd.DataFrame:
        """Get merged TIC scaled matrix."""
        return self.merged_scaled_tic.copy()

    def get_merged_scaled_anchor(self) -> pd.DataFrame:
        """Get merged anchor scaled matrix."""
        return self.merged_scaled_anchor.copy()

    def get_merged_feature_selected_tic(self) -> pd.DataFrame:
        """Get merged TIC feature-selected matrix (X_feature_selected)."""
        return self.merged_feature_selected_tic.copy()

    def get_merged_feature_selected_anchor(self) -> pd.DataFrame:
        """Get merged anchor feature-selected matrix (X_feature_selected)."""
        return self.merged_feature_selected_anchor.copy()

    def get_feature_selection_merged_tic(self) -> pd.DataFrame:
        return self.feature_selection_merged_tic.copy()

    def get_feature_selection_merged_anchor(self) -> pd.DataFrame:
        return self.feature_selection_merged_anchor.copy()

    def get_global_metabolites(self) -> pd.DataFrame:
        return self.global_metabolites.copy()

    def get_global_alignment_detail(self) -> pd.DataFrame:
        return self.global_alignment_detail.copy()

    def get_ratio_curve(self) -> pd.DataFrame:
        return self.ratio_curve.copy()

    def get_ratio_selection(self) -> pd.DataFrame:
        return self.ratio_selection.copy()

    def get_pca_curve(self) -> pd.DataFrame:
        return self.pca_curve.copy()

    def get_pca_selection(self) -> pd.DataFrame:
        return self.pca_selection.copy()

    def reset(self, file_name: str | None = None) -> None:
        for dataset in self._targets(file_name=file_name).values():
            dataset.reset()
        self._reset_global_results()
        logger.info('Reset finished.')
