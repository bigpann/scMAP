"""Read the per-file normalized csv matrices into one cell x feature table."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

_SUFFIX = '_aligned_metabolite_mat_norm_'
OBS_COLS = ['sample', 'sample_id', 'cohort', 'lineage', 'subtype', 'diagnosis_en']


def list_sample_files(norm_dir: str | Path, method: str) -> dict[str, Path]:
    """{sample stem: csv path} for one normalization sub-folder (tic / anchor / gmean)."""
    folder = Path(norm_dir) / method
    if not folder.is_dir():
        raise FileNotFoundError(f'{folder} does not exist; choose one of the sub-folders of {norm_dir}')
    return {p.name.split(_SUFFIX)[0]: p for p in sorted(folder.glob('*.csv'))}


def count_rows(path: str | Path) -> int:
    with open(path, 'rb') as fh:
        return max(sum(1 for _ in fh) - 1, 0)


@dataclass
class CellData:
    X: pd.DataFrame          # cells x features (float32)
    obs: pd.DataFrame        # cells x annotation (see OBS_COLS)

    def __len__(self) -> int:
        return len(self.X)

    def subset(self, mask) -> 'CellData':
        mask = np.asarray(mask, dtype=bool)
        return CellData(self.X.loc[mask], self.obs.loc[mask])


def load_cells(
    norm_dir: str | Path,
    method: str,
    meta: pd.DataFrame,
    cohorts: Iterable[str] | None = None,
    lineages: Iterable[str] | None = None,
    min_cells: int = 50,
    max_cells_per_sample: int | None = None,
    seed: int = 0,
) -> CellData:
    """Load and stack the csv files selected by ``meta``.

    cohorts / lineages: keep only these meta values (None = no restriction; 'unlabeled' is
    only loaded if requested explicitly). Samples with fewer than ``min_cells`` cells are dropped.
    """
    files = list_sample_files(norm_dir, method)
    m = meta[meta.index.isin(files)]
    m = m[m['cohort'] != 'unlabeled'] if cohorts is None else m[m['cohort'].isin(list(cohorts))]
    if lineages is not None:
        m = m[m['lineage'].isin(list(lineages))]
    m = m[m['n_cells'] >= int(min_cells)]
    if m.empty:
        raise ValueError('No samples left after filtering; check cohorts / lineages / min_cells.')

    frames, obs_parts = [], []
    for k, (sample, row) in enumerate(m.iterrows()):
        df = pd.read_csv(files[sample], index_col=0).fillna(0.0).astype('float32')
        if max_cells_per_sample is not None and len(df) > max_cells_per_sample:
            df = df.sample(n=int(max_cells_per_sample), random_state=seed + k).sort_index()
        df.index = [f'{sample}|{i}' for i in df.index]
        frames.append(df)
        o = pd.DataFrame({c: row[c] if c != 'sample' else sample for c in OBS_COLS}, index=df.index)
        obs_parts.append(o)

    X = pd.concat(frames, axis=0, join='inner')
    if X.shape[1] == 0:
        raise ValueError('The csv files share no common feature columns.')
    X.columns = X.columns.astype(str)
    obs = pd.concat(obs_parts).loc[X.index]
    return CellData(X=X, obs=obs)
