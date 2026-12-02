"""Read the November clinical workbook and normalized spectra at run and donor resolution."""
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .loader import list_sample_files

PURE = ('AML', 'T-ALL', 'B-ALL')
GROUPS = (*PURE, 'MPAL', 'Healthy')
FIELDS = {'患者编号': 'donor', '疾病大类': 'diagnosis', '疾病亚型': 'subtype',
          '遗传学特征': 'genetics', '融合基因': 'fusion', '融合分类': 'fusion_class'}


def read_manifest(norm_dir, clinical_file, mode):
    sheet = pd.read_excel(clinical_file, dtype=str)
    stage_col = next(c for c in sheet if c.startswith('分化发育阶段'))
    fields = {**FIELDS, stage_col: 'stage'}
    rows = sheet.loc[pd.to_numeric(sheet['是否上机'], errors='coerce').eq(1)].rename(columns=fields)
    rows['donor'] = rows.donor.str.strip().str.upper()
    rows = rows.set_index('donor')
    files = list_sample_files(norm_dir, mode)
    result = []
    for stem in files:
        donor = re.sub(r'_\d+$', '', stem.upper())
        matched = rows.loc[[donor]]
        info = matched[list(fields.values())[1:]].fillna('').drop_duplicates()
        if len(info) != 1:
            raise ValueError(f'Conflicting clinical records for {donor}')
        record = info.iloc[0].to_dict()
        dx = record['diagnosis']
        group = dx.removeprefix('Cell line_')
        group = 'MPAL' if group.startswith('MPAL_') else group
        group = 'Healthy' if group == 'Healthy controls' else group
        if group not in (*GROUPS, 'AML-R'):
            raise ValueError(f'Unmapped disease class: {dx}')
        cohort = 'line' if dx.startswith('Cell line_') else 'clinical'
        result.append(dict(run=stem, donor=donor, group=group, cohort=cohort, **record))
    manifest = pd.DataFrame(result).set_index('run')
    if not manifest.donor.value_counts().sort_index().equals(rows.index.value_counts().sort_index()):
        raise ValueError('Acquired workbook rows and exported file counts differ by donor')
    manifest['fusion_review'] = (manifest.fusion.eq('Negative') & ~manifest.fusion_class.isin(['Negative', '']))
    return manifest


def load_profiles(norm_dir, mode, manifest, scale, keep_cells=True):
    """Equal weight per file within donor. Positive intensities use the median among detections."""
    files = list_sample_files(norm_dir, mode)
    if set(files) != set(manifest.index):
        raise ValueError(f'{mode}: file set differs from manifest')
    metrics = {'mean': {}, 'positive': {}, 'detection': {}, 'raw_mean': {}}
    cells, qc, peak_counts = {}, [], {}
    panel = None
    for run, info in manifest.iterrows():
        raw = pd.read_csv(files[run], index_col=0, dtype=None).astype('float32')
        if raw.index.has_duplicates or raw.columns.has_duplicates:
            raise ValueError(f'{run}: duplicate cell or feature IDs')
        if panel is None:
            panel = raw.columns
        if not raw.columns.equals(panel):
            raise ValueError(f'{run}: mismatched feature panel')
        clean = raw.replace([np.inf, -np.inf], np.nan).dropna(how='all')
        if clean.empty or (clean < 0).any().any():
            raise ValueError(f'{run}: empty or negative normalized intensities')
        clean = clean.fillna(0)
        detected = clean.gt(0)
        peak_counts[run] = detected.sum(axis=1).value_counts().sort_index()
        transformed = np.log1p(clean * scale)
        metrics['mean'][run] = transformed.mean()
        metrics['raw_mean'][run] = clean.mean()
        metrics['positive'][run] = transformed.where(detected).median()
        metrics['detection'][run] = detected.mean()
        qc.append((run, len(raw), len(clean), len(raw)-len(clean), detected.sum(axis=1).median()))
        if keep_cells and info.group != 'AML-R':
            transformed.index = run + '|' + transformed.index.astype(str)
            cells[run] = transformed
    runs = {k: pd.DataFrame(v).T for k, v in metrics.items()}
    donors = {k: v.groupby(manifest.donor).mean() for k, v in runs.items()}
    qc = pd.DataFrame(qc, columns=['run','exported','valid','invalid','median_peaks']).set_index('run')
    hist = pd.DataFrame(peak_counts).fillna(0).astype(int).sort_index()
    hist.index.name = 'detected_peaks'
    return runs, donors, cells, qc, hist


def lipid_annotations(features, csv_path):
    """Preserve alternative assignments, report chain totals only when candidates agree."""
    ref = pd.read_csv(csv_path)
    names = ref.groupby('Theoretical mass, m/z')['Metabolites assignment']
    rows = []
    for feature in features:
        hits = names.get_group(float(feature)).dropna().unique() if float(feature) in names.groups else []
        candidates = [match for name in hits for match in re.findall(r'([A-Za-z]+)\(([^()]*)\)', name)]
        classes = sorted({c for c, _ in candidates})
        totals = set()
        for _, formula in candidates:
            chains = re.findall(r'(\d+):(\d+)', formula)
            if chains:
                totals.add(tuple(sum(map(int, v)) for v in zip(*chains)))
        carbon, db = next(iter(totals)) if len(totals) == 1 else (np.nan, np.nan)
        rows.append((feature, ' | '.join(hits), '/'.join(classes) or 'unknown', carbon, db))
    return pd.DataFrame(rows, columns=['feature','assignment','lipid_class','carbons','double_bonds']).set_index('feature')

