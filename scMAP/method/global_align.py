from __future__ import annotations

import numpy as np
import pandas as pd


GLOBAL_METABOLITE_COLUMNS = [
    'GlobalMetaboliteID',
    'GlobalMz',
    'FileOccurrence',
    'LocalAssignmentCount',
    'TotalOccurrence',
    'MinFreqAcrossFiles',
    'PositiveCellsInWorstFile',
    'MeanCellToBackgroundRatio',
]

ALIGNMENT_DETAIL_COLUMNS = [
    'File',
    'LocalMetaboliteID',
    'LocalMz',
    'Occurrence',
    'CellToBackgroundRatio',
    'PointWeight',
    'Assigned',
    'GlobalMetaboliteID',
    'GlobalMz',
    'DeltaDa',
    'DeltaPPM',
]


def _mass_tolerance(mz: np.ndarray | float, tol_da: float, ppm: float) -> np.ndarray | float:
    return np.maximum(float(tol_da), np.asarray(mz, dtype=float) * float(ppm) * 1e-6)


def _resolve_cluster_width(tol_da: float, cluster_width: float | None) -> float:
    if cluster_width is None:
        width = max(2.0 * float(tol_da), 1e-6)
    else:
        width = float(cluster_width)
    if width <= 0:
        raise ValueError('cluster_width must be > 0')
    return width


def _nearest_center_assignment(values: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if values.size == 0 or centers.size == 0:
        return np.full(values.size, -1, dtype=np.int32), np.full(values.size, np.inf, dtype=float)

    pos = np.searchsorted(centers, values, side='left')
    left = np.clip(pos - 1, 0, centers.size - 1)
    right = np.clip(pos, 0, centers.size - 1)

    left_diff = np.abs(values - centers[left])
    right_diff = np.abs(values - centers[right])
    choose_right = right_diff < left_diff

    idx = np.where(choose_right, right, left)
    diff = np.where(choose_right, right_diff, left_diff)
    return idx.astype(np.int32), diff.astype(float)


def _cluster_points(
    point_mz: np.ndarray,
    point_weight: np.ndarray,
    tol_da: float,
    ppm: float,
    cluster_width: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = point_mz.size
    if n == 0:
        return np.array([], dtype=float), np.array([], dtype=np.int32)

    centers: list[float] = []
    assignments = np.empty(n, dtype=np.int32)

    current_min = float(point_mz[0])
    weighted_sum = float(point_mz[0]) * float(point_weight[0])
    weight = float(point_weight[0])
    current_center = weighted_sum / max(weight, 1e-12)
    current_cluster = 0
    assignments[0] = current_cluster

    for i in range(1, n):
        mz = float(point_mz[i])
        wt = float(point_weight[i])
        merge_tol = max(float(tol_da), current_center * float(ppm) * 1e-6)
        if abs(mz - current_center) <= merge_tol and (mz - current_min) <= float(cluster_width):
            weighted_sum += mz * wt
            weight += wt
            current_center = weighted_sum / max(weight, 1e-12)
            assignments[i] = current_cluster
        else:
            centers.append(current_center)
            current_cluster += 1
            current_min = mz
            weighted_sum = mz * wt
            weight = wt
            current_center = weighted_sum / max(weight, 1e-12)
            assignments[i] = current_cluster

    centers.append(current_center)
    return np.asarray(centers, dtype=float), assignments


def _safe_ratio_for_weight(values: pd.Series) -> np.ndarray:
    arr = values.astype(float).to_numpy(copy=True)
    finite = np.isfinite(arr) & (arr > 0)
    fill = float(np.nanmax(arr[finite])) if finite.any() else 1.0
    arr[~finite] = fill
    return np.clip(arr, 1e-12, 1e6)


def _compute_point_weights(points: pd.DataFrame, weight: str = 'hybrid') -> np.ndarray:
    occurrence = points['Occurrence'].fillna(0).astype(float).to_numpy()
    occurrence = np.maximum(occurrence, 1.0)
    ratio = _safe_ratio_for_weight(points['CellToBackgroundRatio'])

    mode = weight.lower()
    if mode == 'occurrence':
        return occurrence
    if mode == 'ratio':
        return np.log1p(ratio)
    if mode == 'hybrid':
        return occurrence * np.log1p(ratio)
    raise ValueError("weight must be one of: 'occurrence', 'ratio', 'hybrid'")


def _empty_outputs(file_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    global_metabolites = pd.DataFrame(columns=GLOBAL_METABOLITE_COLUMNS)
    alignment_detail = pd.DataFrame(columns=ALIGNMENT_DETAIL_COLUMNS)
    aligned_mat_dict = {name: pd.DataFrame(index=pd.Index([], name='Cell')) for name in file_names}
    aligned_map_dict = {name: pd.DataFrame(columns=ALIGNMENT_DETAIL_COLUMNS) for name in file_names}
    return global_metabolites, alignment_detail, aligned_mat_dict, aligned_map_dict


def _empty_local_points() -> pd.DataFrame:
    return pd.DataFrame(
        columns=['File', 'LocalMetaboliteID', 'LocalMz', 'Occurrence', 'CellToBackgroundRatio']
    )


def _extract_kept_local_metabolites(file_name: str, screen: pd.DataFrame) -> pd.DataFrame:
    if screen.empty:
        return _empty_local_points()

    work = screen.copy()
    if 'Keep' in work.columns:
        work = work[work['Keep'].fillna(False)]
    if work.empty:
        return _empty_local_points()

    if 'ConsensusID' in work.columns:
        local_id = work['ConsensusID'].astype(str)
    else:
        local_id = pd.Series([f'{file_name}_M_{i + 1:06d}' for i in range(work.shape[0])], index=work.index)

    return pd.DataFrame(
        {
            'File': file_name,
            'LocalMetaboliteID': local_id.to_numpy(),
            'LocalMz': work['ConsensusMz'].astype(float).to_numpy(),
            'Occurrence': work.get('Occurrence', pd.Series(0, index=work.index)).astype(float).to_numpy(),
            'CellToBackgroundRatio': work.get('CellToBackgroundRatio', pd.Series(np.nan, index=work.index)).astype(float).to_numpy(),
        }
    )


def _build_file_feature_max_table(points: pd.DataFrame, feature_idx: np.ndarray) -> pd.DataFrame:
    table = points[['File', 'PointWeight']].copy()
    table['Feature'] = feature_idx.astype(np.int32)
    table = table.sort_values(['File', 'Feature', 'PointWeight'], ascending=[True, True, False], kind='mergesort')
    table = table.drop_duplicates(subset=['File', 'Feature'], keep='first').reset_index(drop=True)
    return table


def _second_merge_centers(
    file_feature_max: pd.DataFrame,
    centers: np.ndarray,
    tol_da: float,
    ppm: float,
    cluster_width: float,
    merge2_beta: float,
    merge2_exclusive: float,
    merge2_min_files: int,
) -> np.ndarray:
    n_features = centers.size
    if n_features <= 1:
        return centers.copy()
    if not (0.0 <= merge2_exclusive <= 1.0):
        raise ValueError('merge2_exclusive must be between 0 and 1')
    if merge2_beta <= 0:
        raise ValueError('merge2_beta must be > 0')
    if merge2_min_files < 1:
        raise ValueError('merge2_min_files must be >= 1')

    file_codes, _ = pd.factorize(file_feature_max['File'], sort=True)
    present = np.zeros((file_codes.max() + 1, n_features), dtype=bool)
    feat = file_feature_max['Feature'].to_numpy(dtype=np.int32)
    present[file_codes, feat] = True

    support = np.bincount(feat, weights=file_feature_max['PointWeight'].to_numpy(dtype=float), minlength=n_features)

    link = np.zeros(max(n_features - 1, 0), dtype=bool)
    for i in range(n_features - 1):
        c1 = float(centers[i])
        c2 = float(centers[i + 1])
        mid = 0.5 * (c1 + c2)
        gap = c2 - c1
        tol = float(merge2_beta) * max(float(tol_da), mid * float(ppm) * 1e-6)

        p1 = present[:, i]
        p2 = present[:, i + 1]
        union = int(np.count_nonzero(p1 | p2))
        xor = int(np.count_nonzero(p1 ^ p2))
        exclusive = (xor / union) if union > 0 else 0.0

        if gap <= tol and union >= int(merge2_min_files) and exclusive >= float(merge2_exclusive):
            link[i] = True

    groups: list[list[int]] = []
    start = 0
    while start < n_features:
        end = start
        while end < n_features - 1 and link[end] and (float(centers[end + 1]) - float(centers[start])) <= float(cluster_width):
            end += 1
        groups.append(list(range(start, end + 1)))
        start = end + 1

    merged_centers = np.empty(len(groups), dtype=float)
    for new_idx, group in enumerate(groups):
        group_idx = np.asarray(group, dtype=np.int32)
        weight = support[group_idx]
        if np.sum(weight) > 0:
            merged_centers[new_idx] = float(np.average(centers[group_idx], weights=weight))
        else:
            merged_centers[new_idx] = float(np.mean(centers[group_idx]))

    return merged_centers


def _reassign_to_centers(points: pd.DataFrame, centers: np.ndarray, tol_da: float, ppm: float) -> pd.DataFrame:
    out = points.copy()
    if centers.size == 0 or out.empty:
        out['Assigned'] = False
        out['Feature'] = -1
        out['GlobalMz'] = np.nan
        out['DeltaDa'] = np.nan
        out['DeltaPPM'] = np.nan
        return out

    values = out['LocalMz'].to_numpy(dtype=float)
    feature_idx, diff = _nearest_center_assignment(values, centers)
    tols = _mass_tolerance(centers[feature_idx], tol_da=tol_da, ppm=ppm)
    assigned = diff <= tols

    out['Assigned'] = assigned
    out['Feature'] = np.where(assigned, feature_idx, -1).astype(np.int32)
    out['GlobalMz'] = np.where(assigned, centers[feature_idx], np.nan)
    out['DeltaDa'] = np.where(assigned, values - centers[feature_idx], np.nan)
    out['DeltaPPM'] = np.where(
        assigned,
        np.divide(values - centers[feature_idx], centers[feature_idx], out=np.zeros_like(values), where=centers[feature_idx] != 0) * 1e6,
        np.nan,
    )
    return out


def _keep_centers_by_file_count(points_assigned: pd.DataFrame, centers: np.ndarray, min_files: int) -> np.ndarray:
    if centers.size == 0:
        return np.array([], dtype=float)
    accepted = points_assigned[points_assigned['Assigned']]
    if accepted.empty:
        return np.array([], dtype=float)
    file_count = accepted.groupby('Feature')['File'].nunique()
    keep_mask = np.zeros(centers.size, dtype=bool)
    keep_mask[file_count.index.to_numpy(dtype=int)] = file_count.to_numpy() >= int(min_files)
    return centers[keep_mask]


def _build_global_metabolites(points_assigned: pd.DataFrame, centers: np.ndarray) -> pd.DataFrame:
    if centers.size == 0:
        return pd.DataFrame(columns=GLOBAL_METABOLITE_COLUMNS)

    accepted = points_assigned[points_assigned['Assigned']].copy()
    if accepted.empty:
        return pd.DataFrame(columns=GLOBAL_METABOLITE_COLUMNS)

    global_ids = np.array([f'GM_{i + 1:06d}' for i in range(centers.size)], dtype=object)
    rows: list[dict[str, float | int | str]] = []
    for idx in range(centers.size):
        block = accepted[accepted['Feature'] == idx]
        if block.empty:
            continue
        rows.append(
            {
                'GlobalMetaboliteID': global_ids[idx],
                'GlobalMz': float(centers[idx]),
                'FileOccurrence': int(block['File'].nunique()),
                'LocalAssignmentCount': int(block.shape[0]),
                'TotalOccurrence': int(np.round(block['Occurrence'].fillna(0).sum())),
                'MinFreqAcrossFiles': np.nan,
                'PositiveCellsInWorstFile': np.nan,
                'MeanCellToBackgroundRatio': float(np.nanmean(block['CellToBackgroundRatio'].to_numpy(dtype=float))),
            }
        )
    return pd.DataFrame(rows, columns=GLOBAL_METABOLITE_COLUMNS)


def _apply_min_freq_all_files(
    detail: pd.DataFrame,
    global_metabolites: pd.DataFrame,
    aligned_mat_dict: dict[str, pd.DataFrame],
    min_freq_all_files: float | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    if min_freq_all_files is not None:
        min_freq_all_files = float(min_freq_all_files)
        if not (0.0 <= min_freq_all_files <= 1.0):
            raise ValueError('min_freq_all_files must be between 0 and 1 when provided')

    if global_metabolites.empty:
        return detail, global_metabolites, aligned_mat_dict

    global_metabolites = global_metabolites.copy()
    id_to_mz = dict(zip(global_metabolites['GlobalMetaboliteID'].astype(str), global_metabolites['GlobalMz'].astype(float)))

    min_freq: dict[str, float] = {gid: np.inf for gid in id_to_mz}
    worst_pos: dict[str, int] = {gid: 0 for gid in id_to_mz}

    for file_name, aligned in aligned_mat_dict.items():
        n_cells = int(aligned.shape[0])
        for gid, mz in id_to_mz.items():
            if n_cells <= 0 or aligned.empty or mz not in aligned.columns:
                freq = 0.0
                pos = 0
            else:
                col = aligned[mz].astype(float)
                pos = int((col > 0).sum())
                freq = float(pos / n_cells)
            if freq < min_freq[gid]:
                min_freq[gid] = freq
                worst_pos[gid] = pos

    min_freq = {gid: (0.0 if not np.isfinite(freq) else float(freq)) for gid, freq in min_freq.items()}

    global_metabolites['MinFreqAcrossFiles'] = global_metabolites['GlobalMetaboliteID'].astype(str).map(min_freq).fillna(0.0).astype(float)
    global_metabolites['PositiveCellsInWorstFile'] = global_metabolites['GlobalMetaboliteID'].astype(str).map(worst_pos).fillna(0).astype(int)

    if min_freq_all_files is None:
        return detail, global_metabolites, aligned_mat_dict

    keep_ids = set(
        global_metabolites.loc[
            global_metabolites['MinFreqAcrossFiles'].fillna(0).astype(float) >= float(min_freq_all_files),
            'GlobalMetaboliteID',
        ].astype(str)
    )

    global_metabolites = global_metabolites[
        global_metabolites['GlobalMetaboliteID'].astype(str).isin(keep_ids)
    ].reset_index(drop=True)

    detail = detail.copy()
    drop_mask = detail['Assigned'].fillna(False) & ~detail['GlobalMetaboliteID'].astype(str).isin(keep_ids)
    detail.loc[drop_mask, 'Assigned'] = False
    detail.loc[drop_mask, ['GlobalMetaboliteID', 'GlobalMz', 'DeltaDa', 'DeltaPPM']] = [pd.NA, np.nan, np.nan, np.nan]

    kept_mz = [id_to_mz[gid] for gid in global_metabolites['GlobalMetaboliteID'].astype(str).tolist()]
    filtered_aligned: dict[str, pd.DataFrame] = {}
    for file_name, aligned in aligned_mat_dict.items():
        cols = [c for c in kept_mz if c in aligned.columns]
        filtered_aligned[file_name] = aligned.loc[:, cols].copy()

    return detail, global_metabolites, filtered_aligned

def _resolve_local_column(columns, target_mz: float) -> float:
    values = np.asarray(columns, dtype=float)
    if values.size == 0:
        raise KeyError('metabolite_mat has no columns')
    idx = int(np.argmin(np.abs(values - float(target_mz))))
    return float(values[idx])


def _build_aligned_mats(
    metabolite_mat_dict: dict[str, pd.DataFrame],
    alignment_detail: pd.DataFrame,
    global_metabolites: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    aligned_mat_dict: dict[str, pd.DataFrame] = {}
    aligned_map_dict: dict[str, pd.DataFrame] = {}

    if global_metabolites.empty:
        for file_name, mat in metabolite_mat_dict.items():
            aligned_mat_dict[file_name] = pd.DataFrame(index=mat.index.copy())
            aligned_map_dict[file_name] = alignment_detail[alignment_detail['File'] == file_name].copy()
        return aligned_mat_dict, aligned_map_dict

    global_order = global_metabolites['GlobalMetaboliteID'].tolist()
    global_mz_lookup = dict(zip(global_metabolites['GlobalMetaboliteID'], global_metabolites['GlobalMz']))

    for file_name, mat in metabolite_mat_dict.items():
        detail_all = alignment_detail[alignment_detail['File'] == file_name].copy()
        detail = detail_all[detail_all['Assigned']].copy()
        aligned_map_dict[file_name] = detail_all

        aligned = pd.DataFrame(0.0, index=mat.index.copy(), columns=global_order)
        if detail.empty or mat.empty:
            aligned.columns = [global_mz_lookup[g] for g in global_order]
            aligned.columns.name = 'GlobalMz'
            aligned_mat_dict[file_name] = aligned
            continue

        for global_id, block in detail.groupby('GlobalMetaboliteID', sort=False):
            series_list = []
            for local_mz in block['LocalMz'].to_numpy(dtype=float):
                matched_col = _resolve_local_column(mat.columns, target_mz=float(local_mz))
                series_list.append(mat[matched_col].astype(float))
            merged = pd.concat(series_list, axis=1).max(axis=1) if len(series_list) > 1 else series_list[0]
            aligned.loc[:, global_id] = merged.to_numpy(dtype=float)

        aligned.columns = [global_mz_lookup[g] for g in global_order]
        aligned.columns.name = 'GlobalMz'
        aligned_mat_dict[file_name] = aligned

    return aligned_mat_dict, aligned_map_dict


def build_global_metabolite_alignment(
    metabolite_screen_dict: dict[str, pd.DataFrame],
    metabolite_mat_dict: dict[str, pd.DataFrame],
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
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    if tol_da < 0:
        raise ValueError('tol_da must be >= 0')
    if ppm < 0:
        raise ValueError('ppm must be >= 0')
    if min_files < 1:
        raise ValueError('min_files must be >= 1')
    if min_freq_all_files is not None and not (0.0 <= float(min_freq_all_files) <= 1.0):
        raise ValueError('min_freq_all_files must be between 0 and 1 when provided')

    file_names = list(metabolite_screen_dict.keys())
    if not file_names:
        return _empty_outputs([])

    point_tables = [_extract_kept_local_metabolites(file_name, metabolite_screen_dict[file_name]) for file_name in file_names]
    points = pd.concat(point_tables, ignore_index=True) if point_tables else pd.DataFrame()
    if points.empty:
        return _empty_outputs(file_names)

    points = points.sort_values(['LocalMz', 'File', 'LocalMetaboliteID'], kind='mergesort').reset_index(drop=True)
    points['PointWeight'] = _compute_point_weights(points, weight=weight)

    cluster_width = _resolve_cluster_width(tol_da=tol_da, cluster_width=cluster_width)
    centers0, _ = _cluster_points(
        point_mz=points['LocalMz'].to_numpy(dtype=float),
        point_weight=points['PointWeight'].to_numpy(dtype=float),
        tol_da=tol_da,
        ppm=ppm,
        cluster_width=cluster_width,
    )
    if centers0.size == 0:
        return _empty_outputs(file_names)

    points0 = _reassign_to_centers(points, centers0, tol_da=tol_da, ppm=ppm)
    centers1 = _keep_centers_by_file_count(points0, centers0, min_files=min_files)
    if centers1.size == 0:
        return _empty_outputs(file_names)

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
            cluster_width=cluster_width,
            merge2_beta=merge2_beta,
            merge2_exclusive=merge2_exclusive,
            merge2_min_files=merge2_min_files,
        )
    else:
        centers2 = centers1.copy()

    points2 = _reassign_to_centers(points, centers2, tol_da=tol_da, ppm=ppm)
    centers3 = _keep_centers_by_file_count(points2, centers2, min_files=min_files)
    if centers3.size == 0:
        return _empty_outputs(file_names)

    detail = _reassign_to_centers(points, centers3, tol_da=tol_da, ppm=ppm)
    global_metabolites = _build_global_metabolites(detail, centers3)
    if global_metabolites.empty:
        return _empty_outputs(file_names)

    global_id_lookup = dict(zip(global_metabolites['GlobalMz'], global_metabolites['GlobalMetaboliteID']))
    detail['GlobalMetaboliteID'] = detail['GlobalMz'].map(global_id_lookup)
    detail = detail[ALIGNMENT_DETAIL_COLUMNS]

    aligned_mat_dict, _ = _build_aligned_mats(
        metabolite_mat_dict=metabolite_mat_dict,
        alignment_detail=detail,
        global_metabolites=global_metabolites,
    )
    detail, global_metabolites, aligned_mat_dict = _apply_min_freq_all_files(
        detail=detail,
        global_metabolites=global_metabolites,
        aligned_mat_dict=aligned_mat_dict,
        min_freq_all_files=min_freq_all_files,
    )
    _, aligned_map_dict = _build_aligned_mats(
        metabolite_mat_dict=metabolite_mat_dict,
        alignment_detail=detail,
        global_metabolites=global_metabolites,
    )
    return global_metabolites, detail, aligned_mat_dict, aligned_map_dict
