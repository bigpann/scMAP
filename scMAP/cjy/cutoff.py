"""Choose the cutoff giving the most events under scMAP_test's strict apex rule."""
from collections import Counter

import numpy as np
import pandas as pd

from scMAP.method.cell_screen import _passes_strict_qc, identify_cells_from_mat


def select_ratio(mat, anchor_mz, *, peak_ratio=0.5, max_scans=5, baseline=0.03):
    """Sweep all distinct counts; break ties by the widest interval, then highest cutoff."""
    anchor = min(mat.columns, key=lambda col: abs(float(col) - anchor_mz))
    xic = mat[anchor].to_numpy(dtype=float)
    if len(xic) == 0 or not np.isfinite(xic).all() or xic.max() <= 0:
        raise ValueError("Expected a finite anchor trace with positive peaks.")
    maximum = xic.max()
    padded = np.pad(xic, 1, constant_values=0)
    boundaries = Counter()
    for length in range(1, min(max_scans, len(xic)) + 1):
        windows = np.lib.stride_tricks.sliding_window_view(xic, length)
        # Exactly this contiguous span exceeds t when max(flanks) <= t < min(span).
        lo = np.maximum(padded[:len(windows)], padded[length+1:])
        hi = windows.min(axis=1)
        for start in np.flatnonzero(lo < hi):
            if length == 1 or _passes_strict_qc(windows[start], peak_ratio):
                boundaries[lo[start]] += 1
                boundaries[hi[start]] -= 1
    levels = sorted(key for key, change in boundaries.items() if change)
    if len(levels) < 2:
        raise ValueError("No events pass the strict peak criteria at any cutoff.")
    counts = np.cumsum([boundaries[key] for key in levels[:-1]])
    widths = np.diff(levels)
    best = max(np.flatnonzero(counts == counts.max()), key=lambda i: (widths[i], levels[i]))
    chosen = float((levels[best] + widths[best] / 2) / maximum)
    rows = []
    for kind, ratio in [("baseline", baseline), ("selected", chosen)]:
        matrix, events, *_ = identify_cells_from_mat(
            mat, anchor_mz, cutoff_ratio=ratio, strict=True, peak_ratio=peak_ratio,
            max_scans=max_scans, event_reduce="apex")
        apex = pd.Index(events.RepresentativeScan)
        if kind == "baseline":
            old = apex
        new = ~apex.isin(old)
        depth = matrix.gt(0).sum(axis=1)
        rows.append(dict(setting=kind, ratio=ratio, events=len(apex), new_apices=new.sum(),
                         lost_apices=len(old.difference(apex)), median_reference_peaks=depth.median(),
                         new_median_reference_peaks=depth.loc[new].median(),
                         single_scan_events=events.ScanCount.eq(1).sum()))
    if rows[-1]["events"] != counts.max():
        raise RuntimeError("Optimal event count disagrees with the scMAP detector.")
    return chosen, pd.DataFrame(rows)
