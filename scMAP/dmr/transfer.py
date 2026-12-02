"""Generalise what was learned on cell lines to the patient cohort."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .classify import Classifier
from .meta import LINEAGES

QUERY_COHORTS = ('patient', 'healthy', 'resistant', 'unknown')


def _sqrtm(cov: np.ndarray, inverse: bool) -> np.ndarray:
    w, v = np.linalg.eigh(cov)
    w = np.clip(w, 1e-8, None)
    return (v * (w ** (-0.5 if inverse else 0.5))) @ v.T


def align_domains(Xref: pd.DataFrame, Xq: pd.DataFrame, method: str = 'none', coral_eps: float = 1.0) -> pd.DataFrame:
    """Reduce the cell-line -> patient shift (the query is moved onto the reference).

    'none'        : untouched
    'standardize' : match per-feature mean / std of the query pool to the reference pool
    'coral'       : match mean and full covariance (CORAL, regularised by ``coral_eps``)
    """
    if method == 'none':
        return Xq
    r, q = Xref.to_numpy(dtype=float), Xq.to_numpy(dtype=float)
    mu_r, mu_q = r.mean(0), q.mean(0)
    if method == 'standardize':
        sd_r, sd_q = r.std(0), q.std(0)
        out = (q - mu_q) / np.where(sd_q > 0, sd_q, 1.0) * sd_r + mu_r
    elif method == 'coral':
        eye = np.eye(r.shape[1])
        cr = np.cov(r, rowvar=False) + coral_eps * eye * np.mean(np.diag(np.cov(r, rowvar=False))) * 0.01
        cq = np.cov(q, rowvar=False) + coral_eps * eye * np.mean(np.diag(np.cov(q, rowvar=False))) * 0.01
        out = (q - mu_q) @ _sqrtm(cq, inverse=True) @ _sqrtm(cr, inverse=False) + mu_r
    else:
        raise ValueError("method must be 'none', 'standardize' or 'coral'")
    return pd.DataFrame(out, index=Xq.index, columns=Xq.columns)


def signature_scores(Xref: pd.DataFrame, Xq: pd.DataFrame, markers: dict, clip: float = 5.0) -> pd.DataFrame:
    """Per-cell lineage signature = mean z(up markers) - mean z(down markers); z uses cell-line mean / std."""
    mu, sd = Xref.mean(0), Xref.std(0).replace(0, 1.0)
    z = ((Xq - mu) / sd).clip(-clip, clip)
    out = {}
    for L, d in markers.items():
        up = [f for f in d.get('up', []) if f in z.columns]
        dn = [f for f in d.get('down', []) if f in z.columns]
        s = np.zeros(len(z))
        if up:
            s = s + z[up].mean(axis=1).to_numpy()
        if dn:
            s = s - z[dn].mean(axis=1).to_numpy()
        out[L] = s
    return pd.DataFrame(out, index=Xq.index)


def aggregate_by_sample(proba: pd.DataFrame, obs: pd.DataFrame, extra: pd.DataFrame | None = None) -> pd.DataFrame:
    """Mean probability / signature per sample + fraction of cells voting for each lineage."""
    key = obs.loc[proba.index, 'sample'].to_numpy()
    agg = proba.groupby(key).mean()
    votes = pd.get_dummies(proba.idxmax(axis=1)).astype(float).groupby(key).mean()
    votes = votes.reindex(columns=proba.columns, fill_value=0.0).add_prefix('vote_')
    agg = agg.join(votes)
    agg.insert(0, 'pred', proba.groupby(key).mean().idxmax(axis=1))
    if extra is not None:
        agg = agg.join(extra.groupby(key).mean().add_prefix('sig_'))
    ann = obs.drop_duplicates('sample').set_index('sample').loc[agg.index, ['cohort', 'lineage', 'diagnosis_en']]
    ann['n_cells'] = pd.Series(key).value_counts().reindex(agg.index).to_numpy()
    return ann.join(agg)


def evaluate_patients(agg: pd.DataFrame, lineages=LINEAGES) -> dict:
    """Score the clinically pure patients (AML -> Myeloid, B-ALL -> B, T-ALL(/ETP) -> T)."""
    pure = agg[(agg['cohort'] == 'patient') & agg['lineage'].isin(list(lineages))]
    out = {'n_pure_patients': int(len(pure))}
    if pure.empty:
        return out
    out['acc'] = float((pure['pred'] == pure['lineage']).mean())
    out['bal_acc'] = float(balanced_accuracy_score(pure['lineage'], pure['pred']))
    out['confusion'] = pd.crosstab(pure['lineage'], pure['pred']).reindex(index=list(lineages), columns=list(lineages), fill_value=0)
    auc = {}
    for L in lineages:
        if L in pure.columns and pure['lineage'].eq(L).any() and (~pure['lineage'].eq(L)).any():
            auc[L] = float(roc_auc_score(pure['lineage'].eq(L), pure[L]))
    out['auc'] = auc
    return out


@dataclass
class TransferResult:
    domain_adapt: str
    cell_proba: pd.DataFrame
    cell_signature: pd.DataFrame | None
    samples: pd.DataFrame
    metrics: dict
    query_X: pd.DataFrame

    def pred_by_diagnosis(self) -> pd.DataFrame:
        """diagnosis x predicted lineage (sample counts) for every query group."""
        return pd.crosstab(self.samples['diagnosis_en'], self.samples['pred'])


def transfer_to_patients(
    clf: Classifier,
    Xt: pd.DataFrame,
    obs: pd.DataFrame,
    markers: dict | None = None,
    domain_adapt: str = 'none',
    ref_cohort: str = 'cell_line',
    query_cohorts=QUERY_COHORTS,
    coral_eps: float = 1.0,
    lineages=LINEAGES,
) -> TransferResult:
    ref_mask = (obs['cohort'] == ref_cohort).to_numpy()
    q_mask = obs['cohort'].isin(list(query_cohorts)).to_numpy()
    Xr, Xq = Xt.loc[ref_mask], Xt.loc[q_mask]
    Xq = align_domains(Xr, Xq, domain_adapt, coral_eps)
    proba = clf.predict_proba(Xq).reindex(columns=list(lineages), fill_value=0.0)
    sig = signature_scores(Xr, Xq, markers) if markers else None
    samples = aggregate_by_sample(proba, obs.loc[q_mask], sig)
    return TransferResult(domain_adapt, proba, sig, samples, evaluate_patients(samples, lineages), Xq)
