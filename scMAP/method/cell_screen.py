from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


CELL_EVENT_COLUMNS = [
    'CellID',
    'ScanStart',
    'ScanEnd',
    'ScanCount',
    'RepresentativeScan',
    'NormalizationScan',
    'NormalizationTIC',
    'NormalizationAnchorIntensity',
    'RequestedAnchorMz',
    'MatchedAnchorMz',
    'AnchorDeltaDa',
    'Threshold',
    'AnchorMaxIntensity',
    'AnchorMeanIntensity',
]

SCREEN_COLUMNS = [
    'ConsensusID',
    'ConsensusMz',
    'Occurrence',
    'RequestedAnchorMz',
    'MatchedAnchorMz',
    'AnchorDeltaDa',
    'TotalScanCount',
    'CellScanCount',
    'BackgroundScanCount',
    'CellNonzeroScans',
    'BackgroundNonzeroScans',
    'CellAvgIntensity',
    'BackgroundAvgIntensity',
    'CellToBackgroundRatio',
    'CellPcIndex',
    'CellPcScoreCorr',
    'CellPcExplainedVarianceRatio',
    'CellPcLoading',
    'Keep',
]

RATIO_CURVE_COLUMNS_PREFIX = 'Count__'
RATIO_CURVE_SUMMARY_COLUMNS = [
    'MinRatio',
    'CountMedian',
    'CountMean',
    'CountMin',
    'CountMax',
    'Selected',
]

RATIO_SELECTION_COLUMNS = [
    'Mode',
    'SelectedMinRatio',
    'RatioMin',
    'RatioMax',
    'RatioStep',
    'RatioStat',
    'FileCount',
]

PCA_CURVE_COLUMNS_PREFIX = 'Count__'
PCA_CURVE_SUMMARY_COLUMNS = [
    'LoadingThreshold',
    'CountMedian',
    'CountMean',
    'CountMin',
    'CountMax',
    'Selected',
]

PCA_SELECTION_COLUMNS = [
    'Mode',
    'SelectedLoadingThreshold',
    'ThresholdMin',
    'ThresholdMax',
    'GridSize',
    'FileCount',
]


def _resolve_anchor_column(columns, anchor_mz: float) -> float:
    values = np.asarray(columns, dtype=float)
    if values.size == 0:
        raise ValueError('mat has no feature columns')
    idx = int(np.argmin(np.abs(values - float(anchor_mz))))
    return float(values[idx])


def _find_events(mask: np.ndarray) -> list[tuple[int, int]]:
    events: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            events.append((start, i - 1))
            start = None
    if start is not None:
        events.append((start, len(mask) - 1))
    return events


def _is_monotonic_single_peak(values: np.ndarray) -> bool:
    if values.size <= 1:
        return True

    diff = np.diff(values.astype(float))
    if np.any(diff == 0):
        return False

    signs = np.sign(diff)
    if np.all(signs > 0) or np.all(signs < 0):
        return True

    change_idx = np.where(signs[:-1] != signs[1:])[0]
    if change_idx.size != 1:
        return False

    split = int(change_idx[0])
    return np.all(signs[: split + 1] > 0) and np.all(signs[split + 1 :] < 0)


def _passes_strict_qc(event: np.ndarray, peak_ratio: float) -> bool:
    peak = float(event.max())
    if peak <= 0:
        return False
    if not _is_monotonic_single_peak(event):
        return False

    peak_count = int(np.sum(event == peak))
    if peak_count != 1:
        return False

    others = event[event < peak]
    return others.size == event.size - 1 and np.all(others < peak_ratio * peak)


def _normalize_event_reduce(event_reduce: str) -> str:
    mode = str(event_reduce).strip().lower()
    if mode not in {'apex', 'mean'}:
        raise ValueError("event_reduce must be one of: 'apex', 'mean'")
    return mode


def _reduce_event_spectrum(
    mat: pd.DataFrame,
    start: int,
    end: int,
    anchor_event: np.ndarray,
    event_reduce: str,
) -> np.ndarray:
    mode = _normalize_event_reduce(event_reduce)
    event_slice = mat.iloc[start : end + 1]
    if mode == 'apex':
        apex_offset = int(np.argmax(anchor_event))
        return event_slice.iloc[apex_offset].to_numpy(dtype=float)
    return event_slice.mean(axis=0).to_numpy(dtype=float)


def _representative_scan(
    mat: pd.DataFrame,
    start: int,
    end: int,
    anchor_event: np.ndarray,
    event_reduce: str,
):
    mode = _normalize_event_reduce(event_reduce)
    if mode != 'apex':
        return pd.NA
    apex_offset = int(np.argmax(anchor_event))
    return int(mat.index[start + apex_offset])


def _normalization_scan(mat: pd.DataFrame, start: int, anchor_event: np.ndarray) -> int:
    apex_offset = int(np.argmax(anchor_event))
    return int(mat.index[start + apex_offset])


def _scan_tic_lookup(raw: pd.DataFrame) -> dict[int, float]:
    if raw is None or raw.empty or 'Intensity' not in raw.columns:
        return {}
    tic = raw.groupby(level=0)['Intensity'].sum().astype(float)
    return {int(scan): float(val) for scan, val in tic.items()}


def _representative_cell_values(
    mat: pd.DataFrame,
    cell_mat: pd.DataFrame,
    cell_events: pd.DataFrame,
    matched_anchor_mz: float,
    event_reduce: str,
) -> tuple[np.ndarray, np.ndarray]:
    if mat.empty or cell_mat.empty or cell_events.empty:
        return np.zeros((0, mat.shape[1]), dtype=float), mat.index.to_numpy()[:0].copy()

    mode = _normalize_event_reduce(event_reduce)
    if mode == 'mean':
        return cell_mat.to_numpy(dtype=float), mat.index.to_numpy()[:0].copy()

    scan_values = mat.index.to_numpy()
    scan_to_pos = {scan: i for i, scan in enumerate(scan_values)}
    anchor_values = mat[matched_anchor_mz].to_numpy(dtype=float)

    rep_rows: list[np.ndarray] = []
    rep_scans: list[int | float] = []
    for event in cell_events.itertuples():
        start_pos = int(scan_to_pos[event.ScanStart])
        end_pos = int(scan_to_pos[event.ScanEnd])
        apex_offset = int(np.argmax(anchor_values[start_pos : end_pos + 1]))
        rep_pos = start_pos + apex_offset
        rep_rows.append(mat.iloc[rep_pos].to_numpy(dtype=float))
        rep_scans.append(scan_values[rep_pos])

    if not rep_rows:
        return np.zeros((0, mat.shape[1]), dtype=float), mat.index.to_numpy()[:0].copy()
    return np.vstack(rep_rows), np.asarray(rep_scans)


def _empty_cell_mat(columns) -> pd.DataFrame:
    return pd.DataFrame(columns=columns, index=pd.Index([], name='Cell'))


def _feature_metadata(columns, consensus: pd.DataFrame) -> pd.DataFrame:
    mz = np.asarray(columns, dtype=float)
    meta = pd.DataFrame({'ConsensusMz': mz})
    if consensus.empty:
        meta['ConsensusID'] = [f'PK_{i + 1:06d}' for i in range(len(meta))]
        meta['Occurrence'] = 0
        return meta[['ConsensusID', 'ConsensusMz', 'Occurrence']]

    source = consensus.copy()
    if 'ConsensusID' not in source.columns:
        source = source.reset_index()
    elif source.index.name is not None:
        source = source.reset_index(drop=True)
    source = (
        source[['ConsensusID', 'ConsensusMz', 'Occurrence']]
        .drop_duplicates(subset=['ConsensusMz'])
        .sort_values('ConsensusMz', kind='mergesort')
    )
    meta = meta.merge(source, on='ConsensusMz', how='left')
    missing = meta['ConsensusID'].isna()
    if missing.any():
        start = int(source.shape[0])
        generated = [f'PK_{start + i + 1:06d}' for i in range(int(missing.sum()))]
        meta.loc[missing, 'ConsensusID'] = generated
        meta.loc[missing, 'Occurrence'] = 0
    meta['Occurrence'] = meta['Occurrence'].fillna(0).astype(int)
    return meta[['ConsensusID', 'ConsensusMz', 'Occurrence']]


def _select_evenly_spaced(values: np.ndarray, n_select: int) -> np.ndarray:
    values = np.asarray(values)
    if n_select <= 0 or values.size == 0:
        return values[:0]
    if n_select >= values.size:
        return values.copy()

    idx = np.floor((np.arange(n_select, dtype=float) + 0.5) * values.size / n_select).astype(int)
    idx = np.clip(idx, 0, values.size - 1)
    return values[idx]


def _ratio_keep_mask(screen: pd.DataFrame, min_ratio: float) -> np.ndarray:
    ratio = screen['CellToBackgroundRatio'].to_numpy(dtype=float)
    cell_nonzero = screen['CellNonzeroScans'].to_numpy(dtype=int) > 0

    keep = cell_nonzero & np.isfinite(ratio) & (ratio >= float(min_ratio))
    keep |= cell_nonzero & np.isinf(ratio)
    return keep


def _pca_keep_mask(screen: pd.DataFrame, loading_threshold: float) -> np.ndarray:
    if loading_threshold <= 0:
        raise ValueError('loading_threshold must be > 0')

    loading = screen['CellPcLoading'].to_numpy(dtype=float)
    cell_nonzero = screen['CellNonzeroScans'].to_numpy(dtype=int) > 0
    keep = cell_nonzero & np.isfinite(loading) & (loading >= float(loading_threshold))
    return keep


def _ratio_grid(ratio_range: tuple[float, float], ratio_step: float) -> np.ndarray:
    if len(ratio_range) != 2:
        raise ValueError('ratio_range must contain exactly two values: (min, max)')
    ratio_min = float(min(ratio_range))
    ratio_max = float(max(ratio_range))
    if ratio_min <= 0 or ratio_max <= 0:
        raise ValueError('ratio_range values must be > 0')
    if ratio_step <= 0:
        raise ValueError('ratio_step must be > 0')

    n_steps = int(np.floor((ratio_max - ratio_min) / ratio_step + 1e-12))
    values = ratio_min + np.arange(n_steps + 1, dtype=float) * float(ratio_step)
    if values[-1] < ratio_max - 1e-9:
        values = np.append(values, ratio_max)
    values = np.unique(np.round(values, 10))
    return values.astype(float)


def _elbow_select(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0:
        return np.nan
    if x.size == 1:
        return float(x[0])
    if np.allclose(y, y[0]):
        return float(np.max(x))

    x_min, x_max = float(np.min(x)), float(np.max(x))
    y_min, y_max = float(np.min(y)), float(np.max(y))
    x_norm = (x - x_min) / max(x_max - x_min, 1e-12)
    y_norm = (y - y_min) / max(y_max - y_min, 1e-12)

    start = np.array([x_norm[0], y_norm[0]], dtype=float)
    end = np.array([x_norm[-1], y_norm[-1]], dtype=float)
    line = end - start
    line_norm = np.linalg.norm(line)
    if line_norm <= 1e-12:
        return float(np.max(x))

    points = np.column_stack([x_norm, y_norm])
    diff = points - start
    distances = np.abs(line[0] * diff[:, 1] - line[1] * diff[:, 0]) / line_norm
    best_idx = int(np.argmax(distances))
    return float(x[best_idx])


def _infer_pca_threshold_range(screen_dict: dict[str, pd.DataFrame]) -> tuple[float, float]:
    values: list[np.ndarray] = []
    for screen in screen_dict.values():
        if screen.empty or 'CellPcLoading' not in screen.columns:
            continue
        arr = screen['CellPcLoading'].to_numpy(dtype=float)
        arr = arr[np.isfinite(arr) & (arr > 0)]
        if arr.size > 0:
            values.append(arr)

    if not values:
        raise ValueError('no positive CellPcLoading values found; PCA threshold cannot be inferred automatically')

    pooled = np.concatenate(values)
    low = float(np.min(pooled))
    high = float(np.max(pooled))
    if high <= 0:
        raise ValueError('all CellPcLoading values are <= 0; PCA threshold cannot be inferred automatically')
    return low, high


def _pca_threshold_grid(
    screen_dict: dict[str, pd.DataFrame],
    threshold_range: tuple[float, float] | None,
    grid_size: int,
) -> np.ndarray:
    if grid_size < 2:
        raise ValueError('pca_grid_size must be >= 2')
    if threshold_range is None:
        threshold_min, threshold_max = _infer_pca_threshold_range(screen_dict)
    else:
        if len(threshold_range) != 2:
            raise ValueError('pca_threshold_range must contain exactly two values: (min, max)')
        threshold_min = float(min(threshold_range))
        threshold_max = float(max(threshold_range))

    if threshold_min <= 0 or threshold_max <= 0:
        raise ValueError('PCA loading thresholds must be > 0')
    if threshold_max < threshold_min:
        raise ValueError('pca_threshold_range max must be >= min')
    if np.isclose(threshold_min, threshold_max):
        return np.array([threshold_min], dtype=float)
    return np.linspace(threshold_min, threshold_max, int(grid_size), dtype=float)


def _corr_with_binary_labels(values: np.ndarray, labels: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels, dtype=float)
    if values.size != labels.size or values.size == 0:
        return np.nan
    if np.allclose(values, values[0]) or np.allclose(labels, labels[0]):
        return np.nan
    corr = np.corrcoef(values, labels)[0, 1]
    return float(corr) if np.isfinite(corr) else np.nan


def _compute_cell_pc_loadings(
    cell_mat: pd.DataFrame,
    bg_scan_mat: pd.DataFrame,
    n_features: int,
    max_components: int = 10,
) -> tuple[np.ndarray, dict[str, float]]:
    loadings = np.full(n_features, np.nan, dtype=float)
    meta = {
        'CellPcIndex': np.nan,
        'CellPcScoreCorr': np.nan,
        'CellPcExplainedVarianceRatio': np.nan,
    }

    if cell_mat.empty or bg_scan_mat.empty or n_features == 0:
        return loadings, meta

    cell_values = cell_mat.to_numpy(dtype=float)
    bg_values = bg_scan_mat.to_numpy(dtype=float)
    x = np.vstack([cell_values, bg_values])
    labels = np.concatenate([
        np.ones(cell_values.shape[0], dtype=float),
        np.zeros(bg_values.shape[0], dtype=float),
    ])

    if x.shape[0] < 3:
        return loadings, meta

    x = np.maximum(x, 0.0)
    x = np.log1p(x)
    col_std = x.std(axis=0, ddof=0)
    valid = np.isfinite(col_std) & (col_std > 0)
    if not np.any(valid):
        return loadings, meta

    x_valid = x[:, valid]
    x_valid = (x_valid - x_valid.mean(axis=0, keepdims=True)) / x_valid.std(axis=0, ddof=0, keepdims=True)

    try:
        _, singular_values, vt = np.linalg.svd(x_valid, full_matrices=False)
    except np.linalg.LinAlgError:
        return loadings, meta

    rank = int(min(vt.shape[0], max_components))
    if rank <= 0:
        return loadings, meta

    scores = x_valid @ vt[:rank].T
    if scores.ndim == 1:
        scores = scores[:, None]

    if x_valid.shape[0] > 1:
        explained_var = (singular_values[:rank] ** 2) / max(x_valid.shape[0] - 1, 1)
    else:
        explained_var = np.zeros(rank, dtype=float)
    total_var = float(np.sum(explained_var))

    corrs = np.array([_corr_with_binary_labels(scores[:, k], labels) for k in range(rank)], dtype=float)
    valid_corr = np.isfinite(corrs)
    if not np.any(valid_corr):
        return loadings, meta

    best_rel = int(np.nanargmax(np.abs(corrs)))
    best_corr = float(corrs[best_rel])
    orient = 1.0 if best_corr >= 0 else -1.0
    component = vt[best_rel] * orient
    loadings[valid] = component

    meta['CellPcIndex'] = float(best_rel + 1)
    meta['CellPcScoreCorr'] = abs(best_corr)
    meta['CellPcExplainedVarianceRatio'] = (
        float(explained_var[best_rel] / total_var) if total_var > 0 else np.nan
    )
    return loadings, meta


def identify_cells_from_mat(
    mat: pd.DataFrame,
    anchor_mz: float,
    cutoff: float | None = None,
    cutoff_ratio: float | None = 0.1,
    strict: bool = True,
    peak_ratio: float = 0.85,
    max_scans: int | None = None,
    event_reduce: str = 'apex',
    raw: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, float, float]:
    if mat.empty:
        empty_events = pd.DataFrame(columns=CELL_EVENT_COLUMNS).set_index('CellID')
        return _empty_cell_mat(mat.columns), empty_events, np.zeros(0, dtype=bool), float(anchor_mz), 0.0
    if not 0 < peak_ratio < 1:
        raise ValueError('peak_ratio must be between 0 and 1')
    if cutoff is None and cutoff_ratio is None:
        raise ValueError('cutoff or cutoff_ratio must be provided')
    if cutoff_ratio is not None and cutoff_ratio <= 0:
        raise ValueError('cutoff_ratio must be > 0')
    if max_scans is not None and max_scans < 1:
        raise ValueError('max_scans must be >= 1')

    event_reduce = _normalize_event_reduce(event_reduce)
    scan_tic_lookup = _scan_tic_lookup(raw)
    anchor_col = _resolve_anchor_column(mat.columns, anchor_mz=anchor_mz)
    xic = mat[anchor_col].astype(float)
    threshold = float(cutoff) if cutoff is not None else float(xic.max()) * float(cutoff_ratio)
    mask = xic.to_numpy() > threshold
    events = _find_events(mask)

    # Store (start, end, cell_name) only — avoid list of full-row ndarrays + DataFrame duplicate (~2x peak RAM).
    kept_spans: list[tuple[int, int, str]] = []
    event_rows: list[dict[str, float | int | str]] = []
    cell_scan_mask = np.zeros(mat.shape[0], dtype=bool)

    for cell_num, (start, end) in enumerate(events, start=1):
        event = xic.iloc[start : end + 1].to_numpy(dtype=float)
        if max_scans is not None and event.size > max_scans:
            continue

        keep = True
        if strict:
            keep = event.size == 1 or _passes_strict_qc(event, peak_ratio=peak_ratio)

        if keep:
            scan_start = mat.index[start]
            scan_end = mat.index[end]
            if scan_start == scan_end:
                cell_name = f'Cell_{cell_num:04d}_scan_{scan_start}'
            else:
                cell_name = f'Cell_{cell_num:04d}_scan_{scan_start}_{scan_end}'
            kept_spans.append((start, end, cell_name))
            cell_scan_mask[start : end + 1] = True
            representative_scan = _representative_scan(
                mat=mat,
                start=start,
                end=end,
                anchor_event=event,
                event_reduce=event_reduce,
            )
            normalization_scan = _normalization_scan(
                mat=mat,
                start=start,
                anchor_event=event,
            )
            event_rows.append(
                {
                    'CellID': cell_name,
                    'ScanStart': int(scan_start),
                    'ScanEnd': int(scan_end),
                    'ScanCount': int(end - start + 1),
                    'RepresentativeScan': representative_scan,
                    'NormalizationScan': int(normalization_scan),
                    'NormalizationTIC': float(scan_tic_lookup.get(int(normalization_scan), np.nan)),
                    'NormalizationAnchorIntensity': float(event.max()),
                    'RequestedAnchorMz': float(anchor_mz),
                    'MatchedAnchorMz': float(anchor_col),
                    'AnchorDeltaDa': float(anchor_col - float(anchor_mz)),
                    'Threshold': float(threshold),
                    'AnchorMaxIntensity': float(event.max()),
                    'AnchorMeanIntensity': float(event.mean()),
                }
            )

    if not kept_spans:
        empty_events = pd.DataFrame(columns=CELL_EVENT_COLUMNS).set_index('CellID')
        return _empty_cell_mat(mat.columns), empty_events, cell_scan_mask, float(anchor_col), float(threshold)

    n_cells = len(kept_spans)
    n_feat = int(mat.shape[1])
    buf = np.empty((n_cells, n_feat), dtype=np.float32)
    for i, (start, end, _) in enumerate(kept_spans):
        event = xic.iloc[start : end + 1].to_numpy(dtype=float)
        row = _reduce_event_spectrum(
            mat=mat,
            start=start,
            end=end,
            anchor_event=event,
            event_reduce=event_reduce,
        )
        buf[i, :] = row.astype(np.float32, copy=False)

    cell_names = [t[2] for t in kept_spans]
    cell_mat = pd.DataFrame(buf, index=pd.Index(cell_names, name='Cell'), columns=mat.columns)
    cell_events = pd.DataFrame(event_rows).set_index('CellID')
    return cell_mat, cell_events, cell_scan_mask, float(anchor_col), float(threshold)


def build_cell_metabolite_screen(
    mat: pd.DataFrame,
    consensus: pd.DataFrame,
    raw: pd.DataFrame | None,
    anchor_mz: float,
    cutoff: float | None = None,
    cutoff_ratio: float | None = 0.1,
    strict: bool = True,
    peak_ratio: float = 0.85,
    max_scans: int | None = None,
    event_reduce: str = 'apex',
    pca_max_components: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cell_mat, cell_events, cell_scan_mask, matched_anchor_mz, _ = identify_cells_from_mat(
        mat=mat,
        anchor_mz=anchor_mz,
        cutoff=cutoff,
        cutoff_ratio=cutoff_ratio,
        strict=strict,
        peak_ratio=peak_ratio,
        max_scans=max_scans,
        event_reduce=event_reduce,
        raw=raw,
    )
    # region agent log
    _debug_log(
        'H2',
        'scMAP/method/cell_screen.py:build_cell_metabolite_screen:post-identify',
        'Cell identification summary',
        {
            'mat_shape': [int(mat.shape[0]), int(mat.shape[1])],
            'cell_events_rows': int(len(cell_events)),
            'cell_mat_shape': [int(cell_mat.shape[0]), int(cell_mat.shape[1])],
            'matched_anchor_mz': float(matched_anchor_mz),
            'cutoff_ratio': None if cutoff_ratio is None else float(cutoff_ratio),
            'strict': bool(strict),
            'max_scans': None if max_scans is None else int(max_scans),
        },
    )
    # endregion

    feature_meta = _feature_metadata(mat.columns, consensus)
    total_scans = int(mat.shape[0])

    if mat.empty:
        screen = pd.DataFrame(columns=SCREEN_COLUMNS)
        return cell_events, screen, cell_mat

    scan_values = mat.index.to_numpy()
    cell_values, _ = _representative_cell_values(
        mat=mat,
        cell_mat=cell_mat,
        cell_events=cell_events,
        matched_anchor_mz=matched_anchor_mz,
        event_reduce=event_reduce,
    )
    non_cell_scans = scan_values[~cell_scan_mask]
    bg_scans = _select_evenly_spaced(non_cell_scans, min(cell_values.shape[0], non_cell_scans.size))

    bg_scan_mat = mat.loc[bg_scans] if bg_scans.size > 0 else mat.iloc[0:0]
    bg_values = bg_scan_mat.to_numpy(dtype=float)

    cell_avg = cell_values.mean(axis=0) if cell_values.size > 0 else np.zeros(mat.shape[1], dtype=float)
    bg_avg = bg_values.mean(axis=0) if bg_values.size > 0 else np.full(mat.shape[1], np.nan, dtype=float)
    cell_nonzero = (cell_values > 0).sum(axis=0).astype(int) if cell_values.size > 0 else np.zeros(mat.shape[1], dtype=int)
    bg_nonzero = (bg_values > 0).sum(axis=0).astype(int) if bg_values.size > 0 else np.zeros(mat.shape[1], dtype=int)

    ratio = np.full(mat.shape[1], np.nan, dtype=float)
    if bg_scans.size > 0:
        has_bg = bg_avg > 0
        ratio[has_bg] = cell_avg[has_bg] / bg_avg[has_bg]
        ratio[~has_bg & (cell_avg > 0)] = np.inf
        ratio[~has_bg & (cell_avg <= 0)] = 0.0

    pca_loading, pca_meta = _compute_cell_pc_loadings(
        cell_mat=cell_mat,
        bg_scan_mat=bg_scan_mat,
        n_features=mat.shape[1],
        max_components=pca_max_components,
    )

    screen = feature_meta.copy()
    screen['RequestedAnchorMz'] = float(anchor_mz)
    screen['MatchedAnchorMz'] = float(matched_anchor_mz)
    screen['AnchorDeltaDa'] = float(matched_anchor_mz - float(anchor_mz))
    screen['TotalScanCount'] = total_scans
    screen['CellScanCount'] = int(cell_values.shape[0])
    screen['BackgroundScanCount'] = int(bg_scans.size)
    screen['CellNonzeroScans'] = cell_nonzero
    screen['BackgroundNonzeroScans'] = bg_nonzero
    screen['CellAvgIntensity'] = cell_avg
    screen['BackgroundAvgIntensity'] = bg_avg
    screen['CellToBackgroundRatio'] = ratio
    screen['CellPcIndex'] = pca_meta['CellPcIndex']
    screen['CellPcScoreCorr'] = pca_meta['CellPcScoreCorr']
    screen['CellPcExplainedVarianceRatio'] = pca_meta['CellPcExplainedVarianceRatio']
    screen['CellPcLoading'] = pca_loading
    screen['Keep'] = False
    screen = screen[SCREEN_COLUMNS]
    return cell_events, screen, cell_mat


def apply_min_ratio_filter(
    screen: pd.DataFrame,
    cell_mat: pd.DataFrame,
    min_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    if min_ratio <= 0:
        raise ValueError('min_ratio must be > 0')

    screen_out = screen.copy()
    if screen_out.empty:
        screen_out['Keep'] = []
        kept_mz = np.array([], dtype=float)
        metabolite_mat = _empty_cell_mat([])
        metabolite_mat.index = cell_mat.index.copy()
        return screen_out, metabolite_mat, kept_mz

    keep = _ratio_keep_mask(screen_out, min_ratio=min_ratio)
    screen_out['Keep'] = keep
    kept_mz = screen_out.loc[keep, 'ConsensusMz'].to_numpy(dtype=float)
    metabolite_mat = cell_mat.loc[:, keep] if not cell_mat.empty else _empty_cell_mat(kept_mz)
    metabolite_mat.columns.name = 'ConsensusMz'
    return screen_out[SCREEN_COLUMNS], metabolite_mat, kept_mz


def apply_pca_loading_filter(
    screen: pd.DataFrame,
    cell_mat: pd.DataFrame,
    loading_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    if loading_threshold <= 0:
        raise ValueError('loading_threshold must be > 0')

    screen_out = screen.copy()
    if screen_out.empty:
        screen_out['Keep'] = []
        kept_mz = np.array([], dtype=float)
        metabolite_mat = _empty_cell_mat([])
        metabolite_mat.index = cell_mat.index.copy()
        return screen_out, metabolite_mat, kept_mz

    keep = _pca_keep_mask(screen_out, loading_threshold=loading_threshold)
    # region agent log
    _debug_log(
        'H3',
        'scMAP/method/cell_screen.py:apply_pca_loading_filter:keep-mask',
        'PCA keep-mask summary',
        {
            'loading_threshold': float(loading_threshold),
            'screen_rows': int(len(screen_out)),
            'kept_count': int(np.count_nonzero(keep)),
            'cell_nonzero_positive': int(np.count_nonzero(screen_out['CellNonzeroScans'].to_numpy(dtype=int) > 0))
            if 'CellNonzeroScans' in screen_out.columns
            else -1,
        },
    )
    # endregion
    screen_out['Keep'] = keep
    kept_mz = screen_out.loc[keep, 'ConsensusMz'].to_numpy(dtype=float)
    metabolite_mat = cell_mat.loc[:, keep] if not cell_mat.empty else _empty_cell_mat(kept_mz)
    metabolite_mat.columns.name = 'ConsensusMz'
    return screen_out[SCREEN_COLUMNS], metabolite_mat, kept_mz


def build_cell_metabolite_tables(
    mat: pd.DataFrame,
    consensus: pd.DataFrame,
    raw: pd.DataFrame | None,
    anchor_mz: float,
    cutoff: float | None = None,
    cutoff_ratio: float | None = 0.1,
    strict: bool = True,
    peak_ratio: float = 0.85,
    max_scans: int | None = None,
    event_reduce: str = 'apex',
    min_ratio: float = 3.0,
    screen_method: str = 'ratio',
    pca_loading_threshold: float = 0.05,
    pca_max_components: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    cell_events, screen, cell_mat = build_cell_metabolite_screen(
        mat=mat,
        consensus=consensus,
        raw=raw,
        anchor_mz=anchor_mz,
        cutoff=cutoff,
        cutoff_ratio=cutoff_ratio,
        strict=strict,
        peak_ratio=peak_ratio,
        max_scans=max_scans,
        event_reduce=event_reduce,
        pca_max_components=pca_max_components,
    )
    method = str(screen_method).lower()
    if method == 'ratio':
        screen, metabolite_mat, kept_mz = apply_min_ratio_filter(screen=screen, cell_mat=cell_mat, min_ratio=min_ratio)
    elif method == 'pca':
        screen, metabolite_mat, kept_mz = apply_pca_loading_filter(
            screen=screen,
            cell_mat=cell_mat,
            loading_threshold=pca_loading_threshold,
        )
    elif method == 'none':
        screen = screen.copy()
        if 'Keep' not in screen.columns:
            screen['Keep'] = True
        else:
            screen['Keep'] = True
        metabolite_mat = cell_mat.copy()
        metabolite_mat.columns.name = 'ConsensusMz'
        kept_mz = screen['ConsensusMz'].to_numpy(dtype=float) if not screen.empty else np.array([], dtype=float)
    else:
        raise ValueError("screen_method must be one of: 'ratio', 'pca', 'none'")
    return cell_events, screen, metabolite_mat, kept_mz


def build_min_ratio_curve(
    screen_dict: dict[str, pd.DataFrame],
    ratio_range: tuple[float, float] = (1.0, 5.0),
    ratio_step: float = 0.1,
    ratio_stat: str = 'median',
) -> tuple[pd.DataFrame, float]:
    if not screen_dict:
        return pd.DataFrame(columns=RATIO_CURVE_SUMMARY_COLUMNS), np.nan

    ratios = _ratio_grid(ratio_range=ratio_range, ratio_step=ratio_step)
    file_names = list(screen_dict.keys())
    rows: list[dict[str, float | int | bool]] = []

    for ratio in ratios:
        row: dict[str, float | int | bool] = {'MinRatio': float(ratio)}
        counts: list[int] = []
        for file_name in file_names:
            screen = screen_dict[file_name]
            count = int(np.count_nonzero(_ratio_keep_mask(screen, min_ratio=float(ratio)))) if not screen.empty else 0
            row[f'{RATIO_CURVE_COLUMNS_PREFIX}{file_name}'] = count
            counts.append(count)
        counts_arr = np.asarray(counts, dtype=float)
        row['CountMedian'] = float(np.median(counts_arr)) if counts_arr.size > 0 else 0.0
        row['CountMean'] = float(np.mean(counts_arr)) if counts_arr.size > 0 else 0.0
        row['CountMin'] = int(np.min(counts_arr)) if counts_arr.size > 0 else 0
        row['CountMax'] = int(np.max(counts_arr)) if counts_arr.size > 0 else 0
        row['Selected'] = False
        rows.append(row)

    curve = pd.DataFrame(rows)
    mode = ratio_stat.lower()
    if mode not in {'median', 'mean'}:
        raise ValueError("ratio_stat must be one of: 'median', 'mean'")
    target_col = 'CountMedian' if mode == 'median' else 'CountMean'

    selected = _elbow_select(
        x=curve['MinRatio'].to_numpy(dtype=float),
        y=curve[target_col].to_numpy(dtype=float),
    )
    curve['Selected'] = np.isclose(curve['MinRatio'].to_numpy(dtype=float), selected)
    curve = curve.sort_values('MinRatio', ascending=False, kind='mergesort').reset_index(drop=True)
    return curve, selected


def build_pca_loading_curve(
    screen_dict: dict[str, pd.DataFrame],
    threshold_range: tuple[float, float] | None = None,
    grid_size: int = 50,
    threshold_stat: str = 'median',
) -> tuple[pd.DataFrame, float]:
    if not screen_dict:
        return pd.DataFrame(columns=PCA_CURVE_SUMMARY_COLUMNS), np.nan

    thresholds = _pca_threshold_grid(
        screen_dict=screen_dict,
        threshold_range=threshold_range,
        grid_size=grid_size,
    )
    file_names = list(screen_dict.keys())
    rows: list[dict[str, float | int | bool]] = []

    for threshold in thresholds:
        row: dict[str, float | int | bool] = {'LoadingThreshold': float(threshold)}
        counts: list[int] = []
        for file_name in file_names:
            screen = screen_dict[file_name]
            count = int(np.count_nonzero(_pca_keep_mask(screen, loading_threshold=float(threshold)))) if not screen.empty else 0
            row[f'{PCA_CURVE_COLUMNS_PREFIX}{file_name}'] = count
            counts.append(count)
        counts_arr = np.asarray(counts, dtype=float)
        row['CountMedian'] = float(np.median(counts_arr)) if counts_arr.size > 0 else 0.0
        row['CountMean'] = float(np.mean(counts_arr)) if counts_arr.size > 0 else 0.0
        row['CountMin'] = int(np.min(counts_arr)) if counts_arr.size > 0 else 0
        row['CountMax'] = int(np.max(counts_arr)) if counts_arr.size > 0 else 0
        row['Selected'] = False
        rows.append(row)

    curve = pd.DataFrame(rows)
    mode = threshold_stat.lower()
    if mode not in {'median', 'mean'}:
        raise ValueError("pca_threshold_stat must be one of: 'median', 'mean'")
    target_col = 'CountMedian' if mode == 'median' else 'CountMean'

    selected = _elbow_select(
        x=curve['LoadingThreshold'].to_numpy(dtype=float),
        y=curve[target_col].to_numpy(dtype=float),
    )
    # region agent log
    _debug_log(
        'H1',
        'scMAP/method/cell_screen.py:build_pca_loading_curve:selected',
        'PCA loading curve selected threshold',
        {
            'threshold_stat': mode,
            'threshold_min': float(np.min(curve['LoadingThreshold'].to_numpy(dtype=float))) if not curve.empty else None,
            'threshold_max': float(np.max(curve['LoadingThreshold'].to_numpy(dtype=float))) if not curve.empty else None,
            'selected_threshold': float(selected) if np.isfinite(selected) else None,
            'count_median_at_max_threshold': float(curve['CountMedian'].iloc[0]) if len(curve) > 0 else None,
            'count_median_at_min_threshold': float(curve['CountMedian'].iloc[-1]) if len(curve) > 0 else None,
        },
    )
    # endregion
    curve['Selected'] = np.isclose(curve['LoadingThreshold'].to_numpy(dtype=float), selected)
    curve = curve.sort_values('LoadingThreshold', ascending=False, kind='mergesort').reset_index(drop=True)
    return curve, selected


def build_ratio_selection_table(
    selected_ratio: float,
    mode: str,
    ratio_range: tuple[float, float] | None,
    ratio_step: float | None,
    ratio_stat: str | None,
    file_count: int,
) -> pd.DataFrame:
    if ratio_range is None:
        ratio_min = np.nan
        ratio_max = np.nan
    else:
        ratio_min = float(min(ratio_range))
        ratio_max = float(max(ratio_range))
    row = {
        'Mode': str(mode),
        'SelectedMinRatio': float(selected_ratio),
        'RatioMin': ratio_min,
        'RatioMax': ratio_max,
        'RatioStep': (np.nan if ratio_step is None else float(ratio_step)),
        'RatioStat': ('' if ratio_stat is None else str(ratio_stat)),
        'FileCount': int(file_count),
    }
    return pd.DataFrame([row], columns=RATIO_SELECTION_COLUMNS)


def build_pca_selection_table(
    selected_threshold: float,
    mode: str,
    threshold_range: tuple[float, float] | None,
    grid_size: int | None,
    file_count: int,
) -> pd.DataFrame:
    if threshold_range is None:
        threshold_min = np.nan
        threshold_max = np.nan
    else:
        threshold_min = float(min(threshold_range))
        threshold_max = float(max(threshold_range))

    row = {
        'Mode': str(mode),
        'SelectedLoadingThreshold': float(selected_threshold),
        'ThresholdMin': threshold_min,
        'ThresholdMax': threshold_max,
        'GridSize': (np.nan if grid_size is None else int(grid_size)),
        'FileCount': int(file_count),
    }
    return pd.DataFrame([row], columns=PCA_SELECTION_COLUMNS)


def save_min_ratio_curve_plot(
    ratio_curve: pd.DataFrame,
    ratio_selection: pd.DataFrame,
    path: str | Path,
) -> None:
    if ratio_curve.empty:
        raise ValueError('ratio_curve is empty; please run gen_cell_metabolites(min_ratio="auto", ...) first')

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    file_cols = [col for col in ratio_curve.columns if col.startswith(RATIO_CURVE_COLUMNS_PREFIX)]
    x = ratio_curve['MinRatio'].to_numpy(dtype=float)

    plt.figure(figsize=(8, 5))
    for col in file_cols:
        plt.plot(x, ratio_curve[col].to_numpy(dtype=float), linewidth=1.0, alpha=0.6)
    plt.plot(x, ratio_curve['CountMedian'].to_numpy(dtype=float), linewidth=2.5, label='Median kept metabolites')

    if not ratio_selection.empty:
        selected = float(ratio_selection.iloc[0]['SelectedMinRatio'])
        plt.axvline(selected, linestyle='--', linewidth=1.5, label=f'Selected min_ratio={selected:.3f}')

    plt.gca().invert_xaxis()
    plt.xlabel('min_ratio')
    plt.ylabel('Kept metabolite count')
    plt.title('min_ratio scan curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_pca_loading_curve_plot(
    pca_curve: pd.DataFrame,
    pca_selection: pd.DataFrame,
    path: str | Path,
) -> None:
    if pca_curve.empty:
        raise ValueError('pca_curve is empty; please run gen_cell_metabolites(screen_method="pca", pca_loading_threshold="auto", ...) first')

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    file_cols = [col for col in pca_curve.columns if col.startswith(PCA_CURVE_COLUMNS_PREFIX)]
    x = pca_curve['LoadingThreshold'].to_numpy(dtype=float)

    plt.figure(figsize=(8, 5))
    for col in file_cols:
        plt.plot(x, pca_curve[col].to_numpy(dtype=float), linewidth=1.0, alpha=0.6)
    plt.plot(x, pca_curve['CountMedian'].to_numpy(dtype=float), linewidth=2.5, label='Median kept metabolites')

    if not pca_selection.empty:
        selected = float(pca_selection.iloc[0]['SelectedLoadingThreshold'])
        plt.axvline(selected, linestyle='--', linewidth=1.5, label=f'Selected loading={selected:.4f}')

    plt.gca().invert_xaxis()
    plt.xlabel('Cell-PC loading threshold')
    plt.ylabel('Kept metabolite count')
    plt.title('Cell-PC loading scan curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
