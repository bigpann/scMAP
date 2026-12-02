"""Sample annotation: map every csv file to (cohort, lineage, subtype, diagnosis)."""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .loader import count_rows, list_sample_files

LINEAGES = ('Myeloid', 'T', 'B')

# cell line (file stem, upper case) -> (lineage, subtype)
DEFAULT_CELL_LINES: dict[str, tuple[str, str]] = {
    'KG1': ('Myeloid', 'M0'),
    'HL60': ('Myeloid', 'M2'),
    'NB4': ('Myeloid', 'M4'),
    'OCI2': ('Myeloid', 'M4'),
    'OCI3': ('Myeloid', 'M4'),
    'MV411': ('Myeloid', 'M5'),
    'THP1': ('Myeloid', 'M5'),
    'U937': ('Myeloid', 'M5'),
    'MOLM13': ('Myeloid', 'M5'),
    'NOMO1': ('Myeloid', 'M5'),
    'HEL': ('Myeloid', 'M6'),
    'PEER': ('T', 'pre-T'),
    'T1': ('T', 'pre-T'),
    'ZYXYT1': ('T', 'pre-T'),
    'MOLT4': ('T', 'cortical-T'),
    'KOPTK1': ('T', 'cortical-T'),
    'CCRF': ('T', 'mature-T'),
    'JURKAT': ('T', 'mature-T'),
    'RS4-11': ('B', 'Pro-B'),
    'SUP': ('B', 'B'),
}

# diagnosis text (all whitespace removed) -> (lineage / group, english label)
DEFAULT_DIAGNOSIS_MAP: dict[str, tuple[str, str]] = {
    'AML': ('Myeloid', 'AML'),
    'B-ALL': ('B', 'B-ALL'),
    'T-ALL': ('T', 'T-ALL'),
    'T-ALL/ETP': ('T', 'T-ALL/ETP'),
    '杂白未分表型': ('MPAL', 'MPAL-undiff'),
    '杂白T/髓系': ('MPAL', 'MPAL-T/My'),
    '杂白B/髓系': ('MPAL', 'MPAL-B/My'),
    '健康供体': ('Healthy', 'Healthy'),
    '耐药': ('Resistant', 'Resistant'),
    '未知': ('Unknown', 'Unknown'),
}

_COHORT_BY_LINEAGE = {
    'Myeloid': 'patient',
    'T': 'patient',
    'B': 'patient',
    'MPAL': 'patient',
    'Healthy': 'healthy',
    'Resistant': 'resistant',
    'Unknown': 'unknown',
}


def normalize_sample_id(name: str) -> str:
    """'BL19460-1' / 'bl19279-1' -> 'BL19460' / 'BL19279' (drop repeat suffix, upper case)."""
    return re.sub(r'-\d+$', '', str(name).strip()).upper()


def _clean_id(value) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip()
    if not s or s.lower() == 'nan':
        return None
    if re.fullmatch(r'\d+\.0', s):
        s = s[:-2]
    return s.upper()


def read_patient_table(path: str | Path, id_col: str = '患者编号', dx_col: str = '疾病诊断') -> pd.DataFrame:
    """Read the clinical sheet -> DataFrame[sample_id, diagnosis] (deduplicated)."""
    path = Path(path)
    df = pd.read_csv(path) if path.suffix.lower() == '.csv' else pd.read_excel(path)
    id_name = id_col if id_col in df.columns else df.columns[1]
    dx_name = dx_col if dx_col in df.columns else df.columns[4]
    out = pd.DataFrame({'sample_id': df[id_name].map(_clean_id), 'diagnosis': df[dx_name]})
    out = out.dropna(subset=['sample_id', 'diagnosis'])
    out['diagnosis'] = out['diagnosis'].astype(str).map(lambda s: re.sub(r'\s+', '', s))
    # the sheet repeats its own header before the resistant block
    out = out[(out['sample_id'] != str(id_name).upper()) & (out['diagnosis'] != str(dx_name))]
    dup = out.groupby('sample_id')['diagnosis'].nunique()
    conflict = dup[dup > 1].index.tolist()
    if conflict:
        warnings.warn(f'Conflicting diagnoses for {conflict}; keeping the first.')
    return out.drop_duplicates('sample_id', keep='first').reset_index(drop=True)


def build_sample_meta(
    norm_dir: str | Path,
    method: str,
    patient_table: str | Path | pd.DataFrame,
    cell_lines: dict[str, tuple[str, str]] | None = None,
    diagnosis_map: dict[str, tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """One row per csv file. Columns: sample_id, cohort, lineage, subtype, diagnosis, diagnosis_en, n_cells.

    cohort: cell_line | patient | healthy | resistant | unknown | unlabeled
    lineage: Myeloid / T / B (cell lines and pure patients), MPAL (mixed), Healthy, Resistant, Unknown, NA (unlabeled)
    """
    cell_lines = {k.upper(): v for k, v in (cell_lines or DEFAULT_CELL_LINES).items()}
    diagnosis_map = diagnosis_map or DEFAULT_DIAGNOSIS_MAP
    if not isinstance(patient_table, pd.DataFrame):
        patient_table = read_patient_table(patient_table)
    dx_by_id = patient_table.set_index('sample_id')['diagnosis'].to_dict()

    files = list_sample_files(norm_dir, method)
    rows = []
    for stem, path in files.items():
        row = dict(sample=stem, sample_id=normalize_sample_id(stem), cohort='unlabeled', lineage=np.nan,
                   subtype=np.nan, diagnosis=np.nan, diagnosis_en=np.nan, n_cells=count_rows(path))
        if stem.upper() in cell_lines:
            lineage, subtype = cell_lines[stem.upper()]
            row.update(sample_id=stem.upper(), cohort='cell_line', lineage=lineage, subtype=subtype,
                       diagnosis_en=f'CellLine-{lineage}')
        elif row['sample_id'] in dx_by_id:
            dx = dx_by_id[row['sample_id']]
            if dx in diagnosis_map:
                lineage, label = diagnosis_map[dx]
                row.update(cohort=_COHORT_BY_LINEAGE.get(lineage, 'patient'), lineage=lineage,
                           diagnosis=dx, diagnosis_en=label)
            else:
                warnings.warn(f'Diagnosis {dx!r} of {stem} is not in diagnosis_map; left unlabeled.')
        rows.append(row)
    return pd.DataFrame(rows).set_index('sample')


def summarize_meta(meta: pd.DataFrame, min_cells: int = 0) -> pd.DataFrame:
    """Samples / cells per cohort x lineage (+ diagnosis for patients)."""
    m = meta[meta['n_cells'] >= min_cells].copy()
    m['lineage'] = m['lineage'].fillna('-')
    m['diagnosis_en'] = m['diagnosis_en'].fillna('-')
    g = m.groupby(['cohort', 'lineage', 'diagnosis_en'])['n_cells']
    return pd.DataFrame({'n_samples': g.size(), 'n_cells': g.sum(), 'median_cells': g.median()})
