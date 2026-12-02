from __future__ import annotations

import numpy as np
import pandas as pd


CONSENSUS_COLUMNS = [
    'ConsensusID',
    'ConsensusMz',
    'ObservedMass',
    'Intensity',
    'DeltaDa',
    'DeltaPPM',
    'Occurrence',
]


def _empty_consensus() -> tuple[pd.DataFrame, np.ndarray]:
    return pd.DataFrame(columns=CONSENSUS_COLUMNS, index=pd.Index([], name='Scan')), np.array([], dtype=float)


def _mass_tolerance(mz: np.ndarray | float, tol_da: float, ppm: float) -> np.ndarray | float:
    return np.maximum(float(tol_da), np.asarray(mz, dtype=float) * float(ppm) * 1e-6)


def _validate_raw(raw: pd.DataFrame) -> None:
    if 'Mass' not in raw.columns or 'Intensity' not in raw.columns:
        raise ValueError("raw must contain 'Mass' and 'Intensity' columns")


def _resolve_bin_step(tol_da: float, bin_step: float | None) -> float:
    if bin_step is None:
        step = float(tol_da) / 10.0 if float(tol_da) > 0 else 1e-4
    else:
        step = float(bin_step)
    if step <= 0:
        raise ValueError('bin_step must be > 0')
    return max(step, 1e-9)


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


def _cluster_bins(
    bin_mz: np.ndarray,
    bin_count: np.ndarray,
    tol_da: float,
    ppm: float,
    cluster_width: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = bin_mz.size
    if n == 0:
        return np.array([], dtype=float), np.array([], dtype=np.int32)

    centers: list[float] = []
    assignments = np.empty(n, dtype=np.int32)

    current_min = float(bin_mz[0])
    weighted_sum = float(bin_mz[0]) * float(bin_count[0])
    weight = float(bin_count[0])
    current_center = weighted_sum / weight
    current_cluster = 0
    assignments[0] = current_cluster

    for i in range(1, n):
        mz = float(bin_mz[i])
        cnt = float(bin_count[i])
        merge_tol = max(float(tol_da), current_center * float(ppm) * 1e-6)
        if abs(mz - current_center) <= merge_tol and (mz - current_min) <= float(cluster_width):
            weighted_sum += mz * cnt
            weight += cnt
            current_center = weighted_sum / weight
            assignments[i] = current_cluster
        else:
            centers.append(current_center)
            current_cluster += 1
            current_min = mz
            weighted_sum = mz * cnt
            weight = cnt
            current_center = weighted_sum / weight
            assignments[i] = current_cluster

    centers.append(current_center)
    return np.asarray(centers, dtype=float), assignments


def _build_scan_feature_table(
    scans: np.ndarray,
    features: np.ndarray,
    masses: np.ndarray,
    intensities: np.ndarray,
) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            'Scan': scans,
            'Feature': features.astype(np.int32),
            'ObservedMass': masses.astype(float),
            'Intensity': intensities.astype(float),
        }
    )
    table = table.sort_values(['Scan', 'Feature', 'Intensity'], ascending=[True, True, False], kind='mergesort')
    table = table.drop_duplicates(subset=['Scan', 'Feature'], keep='first').reset_index(drop=True)
    return table


def _second_merge_plan(
    scan_feature_max: pd.DataFrame,
    centers: np.ndarray,
    tol_da: float,
    ppm: float,
    cluster_width: float,
    merge2_beta: float,
    merge2_exclusive: float,
    merge2_min_union: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_features = centers.size
    if n_features <= 1:
        return np.arange(n_features, dtype=np.int32), centers.copy()

    if not (0.0 <= merge2_exclusive <= 1.0):
        raise ValueError('merge2_exclusive must be between 0 and 1')
    if merge2_beta <= 0:
        raise ValueError('merge2_beta must be > 0')
    if merge2_min_union < 1:
        raise ValueError('merge2_min_union must be >= 1')

    scan_codes, _ = pd.factorize(scan_feature_max['Scan'], sort=True)
    mat = np.zeros((scan_codes.max() + 1, n_features), dtype=float)
    feat = scan_feature_max['Feature'].to_numpy(dtype=np.int32)
    inten = scan_feature_max['Intensity'].to_numpy(dtype=float)
    mat[scan_codes, feat] = inten
    present = mat > 0

    support = np.bincount(feat, minlength=n_features).astype(float)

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

        if gap <= tol and union >= int(merge2_min_union) and exclusive >= float(merge2_exclusive):
            link[i] = True

    groups: list[list[int]] = []
    start = 0
    while start < n_features:
        end = start
        while end < n_features - 1 and link[end] and (float(centers[end + 1]) - float(centers[start])) <= float(cluster_width):
            end += 1
        groups.append(list(range(start, end + 1)))
        start = end + 1

    remap = np.full(n_features, -1, dtype=np.int32)
    merged_centers = np.empty(len(groups), dtype=float)
    for new_idx, group in enumerate(groups):
        group_idx = np.asarray(group, dtype=np.int32)
        remap[group_idx] = new_idx
        weight = support[group_idx]
        if np.sum(weight) > 0:
            merged_centers[new_idx] = float(np.average(centers[group_idx], weights=weight))
        else:
            merged_centers[new_idx] = float(np.mean(centers[group_idx]))

    return remap, merged_centers


def _finalize_consensus_from_table(
    scan_feature_table: pd.DataFrame,
    consensus_mz: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    if scan_feature_table.empty or consensus_mz.size == 0:
        return _empty_consensus()

    feature = scan_feature_table['Feature'].to_numpy(dtype=np.int32)
    occurrence = np.bincount(feature, minlength=consensus_mz.size).astype(np.int32)
    consensus_id = np.array([f'PK_{i + 1:06d}' for i in range(consensus_mz.size)], dtype=object)

    observed = scan_feature_table['ObservedMass'].to_numpy(dtype=float)
    assigned_centers = consensus_mz[feature]
    delta_da = observed - assigned_centers
    delta_ppm = np.divide(
        delta_da,
        assigned_centers,
        out=np.zeros_like(delta_da, dtype=float),
        where=assigned_centers != 0,
    ) * 1e6

    consensus = pd.DataFrame(
        {
            'Scan': scan_feature_table['Scan'].to_numpy(),
            'ConsensusID': consensus_id[feature],
            'ConsensusMz': assigned_centers,
            'ObservedMass': observed,
            'Intensity': scan_feature_table['Intensity'].to_numpy(dtype=float),
            'DeltaDa': delta_da,
            'DeltaPPM': delta_ppm,
            'Occurrence': occurrence[feature],
        }
    ).set_index('Scan')
    consensus = consensus.sort_index(kind='mergesort')
    return consensus, consensus_mz.astype(float)


def build_consensus(
    raw: pd.DataFrame,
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
) -> tuple[pd.DataFrame, np.ndarray]:
    if raw.empty:
        return _empty_consensus()
    if tol_da < 0:
        raise ValueError('tol_da must be >= 0')
    if ppm < 0:
        raise ValueError('ppm must be >= 0')
    if min_occ < 1:
        raise ValueError('min_occ must be >= 1')

    _validate_raw(raw)

    work = raw[['Mass', 'Intensity']].copy()
    work['Mass'] = work['Mass'].astype(float)
    work['Intensity'] = work['Intensity'].astype(float)

    masses = work['Mass'].to_numpy(dtype=float)
    intensities = work['Intensity'].to_numpy(dtype=float)
    scans = work.index.to_numpy()
    if masses.size == 0:
        return _empty_consensus()

    step = _resolve_bin_step(tol_da=tol_da, bin_step=bin_step)
    min_bin_count = int(min_occ if min_bin_count is None else min_bin_count)
    if min_bin_count < 1:
        raise ValueError('min_bin_count must be >= 1')
    cluster_width = _resolve_cluster_width(tol_da=tol_da, cluster_width=cluster_width)
    assign_tol_max = None if assign_tol_max is None else float(assign_tol_max)
    if assign_tol_max is not None and assign_tol_max <= 0:
        raise ValueError('assign_tol_max must be > 0 when provided')

    bin_ids = np.rint(masses / step).astype(np.int64)
    unique_bins, inverse, bin_counts = np.unique(bin_ids, return_inverse=True, return_counts=True)

    keep_bin_mask = bin_counts >= min_bin_count
    if not np.any(keep_bin_mask):
        return _empty_consensus()

    keep_point_mask = keep_bin_mask[inverse]
    masses_kept = masses[keep_point_mask]
    intensities_kept = intensities[keep_point_mask]
    scans_kept = scans[keep_point_mask]
    inverse_kept = inverse[keep_point_mask]

    kept_inverse_unique, kept_inverse_count = np.unique(inverse_kept, return_counts=True)
    bin_mass_sum = np.bincount(inverse_kept, weights=masses_kept, minlength=unique_bins.size)[kept_inverse_unique]
    kept_bin_mz = bin_mass_sum / kept_inverse_count.astype(float)
    kept_bin_count = kept_inverse_count.astype(np.int32)

    centers, _ = _cluster_bins(
        bin_mz=kept_bin_mz,
        bin_count=kept_bin_count,
        tol_da=tol_da,
        ppm=ppm,
        cluster_width=cluster_width,
    )
    if centers.size == 0:
        return _empty_consensus()

    assigned_idx, assigned_diff = _nearest_center_assignment(masses_kept, centers)
    point_tols = _mass_tolerance(centers[assigned_idx], tol_da=tol_da, ppm=ppm)
    if assign_tol_max is not None:
        point_tols = np.minimum(point_tols, assign_tol_max)
    accept_mask = assigned_diff <= point_tols
    if not np.any(accept_mask):
        return _empty_consensus()

    scans_acc = scans_kept[accept_mask]
    masses_acc = masses_kept[accept_mask]
    intensities_acc = intensities_kept[accept_mask]
    assigned_acc = assigned_idx[accept_mask]

    feature_occ = np.bincount(assigned_acc, minlength=centers.size)
    keep_feature_mask = feature_occ >= int(min_occ)
    if not np.any(keep_feature_mask):
        return _empty_consensus()

    point_keep_feature = keep_feature_mask[assigned_acc]
    scans_acc = scans_acc[point_keep_feature]
    masses_acc = masses_acc[point_keep_feature]
    intensities_acc = intensities_acc[point_keep_feature]
    assigned_acc = assigned_acc[point_keep_feature]

    kept_feature_old = np.flatnonzero(keep_feature_mask)
    centers_kept = centers[kept_feature_old]
    remap = np.full(centers.size, -1, dtype=np.int32)
    remap[kept_feature_old] = np.arange(kept_feature_old.size, dtype=np.int32)
    assigned_final = remap[assigned_acc]

    if not merge2:
        consensus_mz = centers_kept.astype(float)
        consensus_id = np.array([f'PK_{i + 1:06d}' for i in range(consensus_mz.size)], dtype=object)
        occurrence = np.bincount(assigned_final, minlength=consensus_mz.size).astype(np.int32)[assigned_final]
        assigned_centers = consensus_mz[assigned_final]
        delta_da = masses_acc - assigned_centers
        delta_ppm = np.divide(
            delta_da,
            assigned_centers,
            out=np.zeros_like(delta_da, dtype=float),
            where=assigned_centers != 0,
        ) * 1e6

        consensus = pd.DataFrame(
            {
                'Scan': scans_acc,
                'ConsensusID': consensus_id[assigned_final],
                'ConsensusMz': assigned_centers,
                'ObservedMass': masses_acc,
                'Intensity': intensities_acc,
                'DeltaDa': delta_da,
                'DeltaPPM': delta_ppm,
                'Occurrence': occurrence,
            }
        ).set_index('Scan')
        consensus = consensus.sort_index(kind='mergesort')
        return consensus, consensus_mz

    scan_feature_max = _build_scan_feature_table(
        scans=scans_acc,
        features=assigned_final,
        masses=masses_acc,
        intensities=intensities_acc,
    )
    if scan_feature_max.empty:
        return _empty_consensus()

    merge_remap, merged_centers = _second_merge_plan(
        scan_feature_max=scan_feature_max,
        centers=centers_kept,
        tol_da=tol_da,
        ppm=ppm,
        cluster_width=cluster_width,
        merge2_beta=merge2_beta,
        merge2_exclusive=merge2_exclusive,
        merge2_min_union=merge2_min_union,
    )

    scan_feature_max['Feature'] = merge_remap[scan_feature_max['Feature'].to_numpy(dtype=np.int32)]
    scan_feature_max = scan_feature_max.sort_values(
        ['Scan', 'Feature', 'Intensity'],
        ascending=[True, True, False],
        kind='mergesort',
    )
    scan_feature_max = scan_feature_max.drop_duplicates(subset=['Scan', 'Feature'], keep='first').reset_index(drop=True)

    final_occ = np.bincount(scan_feature_max['Feature'].to_numpy(dtype=np.int32), minlength=merged_centers.size)
    keep_final = final_occ >= int(min_occ)
    if not np.any(keep_final):
        return _empty_consensus()

    scan_feature_max = scan_feature_max[keep_final[scan_feature_max['Feature'].to_numpy(dtype=np.int32)]].copy()
    kept_old_final = np.flatnonzero(keep_final)
    centers_final = merged_centers[kept_old_final]
    final_remap = np.full(merged_centers.size, -1, dtype=np.int32)
    final_remap[kept_old_final] = np.arange(kept_old_final.size, dtype=np.int32)
    scan_feature_max['Feature'] = final_remap[scan_feature_max['Feature'].to_numpy(dtype=np.int32)]

    return _finalize_consensus_from_table(scan_feature_max, centers_final)


def consensus_to_mat(
    consensus: pd.DataFrame,
    consensus_mz: np.ndarray,
    scan_index: pd.Index,
) -> pd.DataFrame:
    if consensus.empty or consensus_mz.size == 0:
        empty = np.zeros((len(scan_index), len(consensus_mz)), dtype=float)
        mat = pd.DataFrame(empty, index=scan_index, columns=consensus_mz)
        mat.index.name = 'Scan'
        mat.columns.name = 'ConsensusMz'
        return mat

    row_idx = scan_index.get_indexer(consensus.index.to_numpy())
    valid = row_idx >= 0
    if not np.any(valid):
        empty = np.zeros((len(scan_index), len(consensus_mz)), dtype=float)
        mat = pd.DataFrame(empty, index=scan_index, columns=consensus_mz)
        mat.index.name = 'Scan'
        mat.columns.name = 'ConsensusMz'
        return mat

    col_vals = consensus['ConsensusMz'].to_numpy(dtype=float)[valid]
    col_idx = np.searchsorted(consensus_mz, col_vals)
    col_idx = np.clip(col_idx, 0, max(consensus_mz.size - 1, 0))
    intensity = consensus['Intensity'].to_numpy(dtype=float)[valid]
    row_idx = row_idx[valid]

    mat_array = np.zeros((len(scan_index), len(consensus_mz)), dtype=float)
    np.add.at(mat_array, (row_idx, col_idx), intensity)

    mat = pd.DataFrame(mat_array, index=scan_index, columns=consensus_mz)
    mat.index.name = 'Scan'
    mat.columns.name = 'ConsensusMz'
    return mat
