from __future__ import annotations

import numpy as np
import pandas as pd

from scMAP.method.global_align import (
    _build_aligned_mats,
    _build_file_feature_max_table,
    _build_global_metabolites,
    _cluster_points,
    _compute_point_weights,
    _extract_kept_local_metabolites,
    _keep_centers_by_file_count,
    _reassign_to_centers,
    _resolve_cluster_width,
    _second_merge_centers,
)


def build_shared_space_with_stable_merge2(
    ms,
    *,
    tol_da: float = 0.002,
    ppm: float = 5.0,
    cluster_width: float = 0.004,
    min_files: int = 1,
    merge2: bool = True,
    merge2_beta: float = 1.5,
    merge2_exclusive: float = 0.9,
    merge2_min_files: int = 2,
    weight: str = 'hybrid',
):
    screen_dict = {}
    mat_dict = {}
    for file_name, ms_data in ms.data.items():
        mat = ms_data.mat.copy()
        mat.columns = mat.columns.astype(float)
        mat.columns.name = 'ConsensusMz'

        if ms_data.consensus.empty:
            screen = pd.DataFrame(
                {
                    'ConsensusID': [f'{file_name}_M_{i + 1:06d}' for i in range(mat.shape[1])],
                    'ConsensusMz': mat.columns.to_numpy(dtype=float),
                    'Occurrence': 0,
                }
            )
        else:
            src = ms_data.consensus.copy()
            if 'ConsensusID' not in src.columns:
                src = src.reset_index()
            src = src[['ConsensusID', 'ConsensusMz', 'Occurrence']].drop_duplicates(subset=['ConsensusMz'])
            screen = pd.DataFrame({'ConsensusMz': mat.columns.to_numpy(dtype=float)}).merge(src, on='ConsensusMz', how='left')
            missing = screen['ConsensusID'].isna()
            if missing.any():
                screen.loc[missing, 'ConsensusID'] = [f'{file_name}_M_{i + 1:06d}' for i in range(int(missing.sum()))]
            screen['Occurrence'] = screen['Occurrence'].fillna(0).astype(int)

        screen['Keep'] = True
        screen_dict[file_name] = screen[['ConsensusID', 'ConsensusMz', 'Occurrence', 'Keep']]
        mat_dict[file_name] = mat

    point_tables = [_extract_kept_local_metabolites(name, screen_dict[name]) for name in screen_dict]
    points = pd.concat(point_tables, ignore_index=True) if point_tables else pd.DataFrame()
    if points.empty:
        raise ValueError('No points available for global shared-space construction')

    points = points.sort_values(['LocalMz', 'File', 'LocalMetaboliteID'], kind='mergesort').reset_index(drop=True)
    points['PointWeight'] = _compute_point_weights(points, weight=weight)

    cw = _resolve_cluster_width(tol_da=tol_da, cluster_width=cluster_width)
    centers0, _ = _cluster_points(
        point_mz=points['LocalMz'].to_numpy(dtype=float),
        point_weight=points['PointWeight'].to_numpy(dtype=float),
        tol_da=tol_da,
        ppm=ppm,
        cluster_width=cw,
    )
    if centers0.size == 0:
        raise ValueError('No global centers were generated')

    points0 = _reassign_to_centers(points, centers0, tol_da=tol_da, ppm=ppm)
    centers1 = _keep_centers_by_file_count(points0, centers0, min_files=min_files)
    if centers1.size == 0:
        raise ValueError('No centers survived min_files constraint')

    if merge2 and centers1.size > 1:
        points1 = _reassign_to_centers(points, centers1, tol_da=tol_da, ppm=ppm)
        file_feature_max = _build_file_feature_max_table(
            points1[points1['Assigned']],
            points1.loc[points1['Assigned'], 'Feature'].to_numpy(dtype=np.int32),
        )
        centers2 = _second_merge_centers(
            file_feature_max=file_feature_max,
            centers=centers1,
            tol_da=tol_da,
            ppm=ppm,
            cluster_width=cw,
            merge2_beta=merge2_beta,
            merge2_exclusive=merge2_exclusive,
            merge2_min_files=merge2_min_files,
        )
    else:
        centers2 = centers1.copy()

    points2 = _reassign_to_centers(points, centers2, tol_da=tol_da, ppm=ppm)
    centers3 = _keep_centers_by_file_count(points2, centers2, min_files=min_files)
    if centers3.size == 0:
        raise ValueError('No centers survived after second-pass filtering')

    detail = _reassign_to_centers(points, centers3, tol_da=tol_da, ppm=ppm)
    global_metabolites = _build_global_metabolites(detail, centers3)
    if global_metabolites.empty:
        raise ValueError('No global metabolites built from aligned points')

    global_id_lookup = dict(zip(global_metabolites['GlobalMz'], global_metabolites['GlobalMetaboliteID']))
    detail['GlobalMetaboliteID'] = detail['GlobalMz'].map(global_id_lookup)

    aligned_mat_dict, aligned_map_dict = _build_aligned_mats(
        metabolite_mat_dict=mat_dict,
        alignment_detail=detail,
        global_metabolites=global_metabolites,
    )

    global_mz = global_metabolites['GlobalMz'].to_numpy(dtype=float)
    global_consensus = pd.DataFrame(
        {
            'ConsensusID': [f'GLB_{i + 1:06d}' for i in range(global_mz.size)],
            'ConsensusMz': global_mz,
            'Occurrence': global_metabolites['FileOccurrence'].fillna(0).to_numpy(dtype=int),
        }
    )

    for file_name, ms_data in ms.data.items():
        aligned = aligned_mat_dict[file_name].copy()
        aligned.columns = aligned.columns.astype(float)
        aligned.columns.name = 'ConsensusMz'
        ms_data.mat = aligned
        ms_data.consensus = global_consensus.copy()
        ms_data.consensus_mz = global_mz.copy()
        ms_data.aligned_metabolite_map = aligned_map_dict.get(file_name, pd.DataFrame()).copy()

    ms.global_metabolites = global_metabolites.copy()
    ms.global_alignment_detail = detail.copy()

    print(f'Global shared metabolite space (stable merge2 strategy) size: {global_mz.size}')
    return global_mz.size
