"""Notebook entry points. Each section owns its exports; computations live in cohort, clinical and figures."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display
from scipy.stats import hypergeom

from . import clinical, cohort, figures, guide
from .cohort import PURE
from .plot import preview_saved_figures


@dataclass
class Study:
    norm_dir: Path
    output_dir: Path
    mode: str
    log_scales: dict[str, float]
    seed: int
    manifest: pd.DataFrame
    donors: pd.DataFrame
    runs: dict[str, pd.DataFrame]
    profiles: dict[str, pd.DataFrame]
    cells: dict[str, pd.DataFrame]
    qc: pd.DataFrame
    peak_counts: pd.DataFrame
    annotation: pd.DataFrame

    def folder(self, name: str) -> Path:
        folder = self.output_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def pure_patients(self) -> pd.Series:
        donors = self.donors
        keep = donors.cohort.eq('clinical') & donors.group.isin(clinical.PURE)
        return donors.loc[keep, 'group']

    def mixed_patients(self) -> pd.Series:
        donors = self.donors
        keep = donors.cohort.eq('clinical') & donors.group.eq('MPAL')
        return pd.Series(np.where(donors.loc[keep, 'diagnosis'].eq('MPAL_B/M'), 'B/M', 'T/M'),
                         index=donors.index[keep])


def load_study(*, norm_dir, clinical_file, lipid_csv, output_root, mode, log_scales, seed=0) -> Study:
    manifest = cohort.read_manifest(norm_dir, clinical_file, mode)
    runs, profiles, cells, qc, peak_counts = cohort.load_profiles(norm_dir, mode, manifest, log_scales[mode])
    donors = manifest.drop_duplicates('donor').set_index('donor')
    manifest['same_donor_runs'] = manifest.groupby('donor')['donor'].transform('size')
    return Study(
        norm_dir=Path(norm_dir), output_dir=Path(output_root) / mode, mode=mode,
        log_scales=dict(log_scales), seed=seed, manifest=manifest, donors=donors, runs=runs,
        profiles=profiles, cells=cells, qc=qc, peak_counts=peak_counts,
        annotation=cohort.lipid_annotations(profiles['mean'].columns, lipid_csv),
    )


def _cells_for(study: Study, mode: str):
    if mode == study.mode:
        return study.cells
    _, _, cells, _, _ = cohort.load_profiles(study.norm_dir, mode, study.manifest,
                                             study.log_scales[mode], keep_cells=True)
    return cells


@preview_saved_figures(guide.notebook_caption)
def cohort_qc(study: Study) -> None:
    """01 · Sample counts, repeat acquisitions and per-file QC."""
    summary = figures.cohort_qc(study.manifest, study.qc, study.peak_counts, study.folder('01_cohort'))
    repeats = study.manifest.loc[study.manifest.same_donor_runs.gt(1), ['donor','diagnosis','same_donor_runs']]
    display(summary, repeats)


@dataclass
class LipidResults:
    contrasts: pd.DataFrame
    shared: pd.DataFrame


@preview_saved_figures(guide.notebook_caption)
def lipid_signatures(study: Study, *, q_cutoff=0.05, q_candidate=0.10, min_effect=0.3,
                     top_n=14) -> LipidResults:
    """03 · Shared direction against healthy, disease-specific peaks and class shares."""
    if not 0 < q_cutoff <= q_candidate <= 1 or not isinstance(top_n, int) or top_n < 1:
        raise ValueError('need 0 < q_cutoff <= q_candidate <= 1 and a positive top_n')
    folder = study.folder('03_lipids')
    table = clinical.disease_contrasts(
        {m: study.profiles[m] for m in ('mean', 'positive', 'detection')}, study.donors)
    figures.save_table(table.merge(study.annotation, left_on='feature', right_index=True),
                       folder, 'patient_contrasts')
    shared = clinical.shared_evidence(table, q_primary=q_cutoff, q_candidate=q_candidate,
                                      min_effect=min_effect)
    figures.shared_figure(shared, study.annotation, folder, top_n=top_n)
    figures.specific_figure(table, study.annotation, folder)
    shares, counts = clinical.class_profiles(study.profiles['raw_mean'], study.annotation)
    patients = study.donors.index[study.donors.cohort.eq('clinical')]
    shares = shares.loc[shares.index.intersection(patients)]
    figures.save_table(counts.rename('n_peaks').to_frame(), folder, 'class_panel')
    class_table = clinical.disease_contrasts({'class_share': shares}, study.donors)
    figures.class_share_figure(shares, class_table, study.donors, folder)
    display(shared.tier.value_counts().rename('peaks'))
    return LipidResults(table, shared)


@preview_saved_figures(guide.notebook_caption)
def joint_analysis(study: Study, *, mode='sum', peak_min=0.20, n_clusters=8) -> dict:
    """04 · The four groups in one embedding, and where the mixed cells sit."""
    folder = study.folder('04_joint')
    labels = pd.concat([study.pure_patients(), pd.Series('MPAL', index=study.mixed_patients().index)])
    space = clinical.joint_space(_cells_for(study, mode), study.manifest, labels,
                                 peak_min=peak_min, n_clusters=n_clusters, seed=study.seed)
    figures.joint_figure(space, folder)
    display(space['patient_share'].round(2))
    display(space['composition'].round(2))
    print(f'{mode} 归一化，{space["panel_size"]} 个峰，{n_clusters} 个无监督簇')
    return space


@dataclass
class LineageReference:
    validation: pd.DataFrame
    summary: pd.DataFrame
    scores: pd.Series


@preview_saved_figures(guide.notebook_caption)
def mpal_reference(study: Study, *, mode='sum', peak_min=0.20, k=15, cell_cap=300,
                   model='logistic') -> LineageReference:
    """05 · One classifier on pure patients, then the same model applied to the mixed patients."""
    folder = study.folder('05_models')
    label = study.pure_patients()
    clinical_label = study.mixed_patients()
    result, _, p_t, n_panel = clinical.lineage_transfer(
        _cells_for(study, mode), study.manifest, label, list(clinical_label.index),
        peak_min=peak_min, k=k, cap=cell_cap, seed=study.seed, model=model)
    summary = clinical.lineage_transfer_summary(result, p_t, clinical_label)
    summary.insert(0, 'model', model)
    figures.final_figure(result, summary, p_t, clinical_label, folder)
    display(summary.round(3))
    print(f'{mode} 归一化，{n_panel} 个峰，{model}')
    return LineageReference(result, summary, p_t)


@preview_saved_figures(guide.notebook_caption)
def class_markers(study: Study, *, mode='sum', top=6, direction='up') -> pd.DataFrame:
    """Ranked one-vs-rest markers for AML, T-ALL and B-ALL at the patient level."""
    folder = study.output_dir / '03_lipids'
    folder.mkdir(parents=True, exist_ok=True)
    mean = study.profiles['mean']
    label = study.pure_patients()
    table = clinical.class_markers(mean, label, top=top, direction=direction,
                                   seed=study.seed)
    figures.marker_figure(table, mean, label, folder)
    print(f'类 marker：{len(table)} 行，已写入 {folder}')
    return table


def model_notes(study: Study, *, mode='sum', model='logistic') -> pd.DataFrame:
    """05 · Which peaks the classifier leans on, and how far shuffling them costs accuracy."""
    folder = study.folder('05_models')
    label = study.pure_patients()
    coef, importance, ablation = clinical.model_importance(
        _cells_for(study, mode), study.manifest, label, model=model)
    panel = list(coef.index)
    figures.model_importance_figure(coef, importance, ablation, study.annotation, folder)
    display(coef.abs().max(axis=1).sort_values(ascending=False).head(10).round(3))
    print('读图指南', guide.write_guide(study.output_dir))
    return coef


@preview_saved_figures(guide.notebook_caption)
def model_comparison(study: Study, *, mode='sum', peak_min=0.20, cell_cap=300) -> pd.DataFrame:
    """05 · The same pipeline with eight learners, for the robustness table."""
    folder = study.folder('05_models')
    table = clinical.model_sweep(_cells_for(study, mode), study.manifest, study.pure_patients(),
                                 list(study.mixed_patients().index), study.mixed_patients(),
                                 peak_min=peak_min, cap=cell_cap, seed=study.seed)
    figures.model_comparison_figure(table, 'logistic', folder)
    display(table.round(3))
    print('读图指南', guide.write_guide(study.output_dir))
    return table

