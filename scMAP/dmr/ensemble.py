"""Nested, ensembled patient-level lineage classifier (AML / T-ALL / B-ALL).

Honest evaluation first: every choice that looks at labels (feature pre-selection with SelectKBest, the number of
features k, the regularisation C) is made *inside* each leave-one-patient-out fold by an inner repeated stratified CV,
so the held-out patient never influences its own model.

Sample-level representations (one row per sample):
  mean   mean of log1p intensity over all cells (zeros included)
  mpos0  mean intensity over the cells where the feature is detected; 0 if never detected (separates intensity from sparsity)
  mposI  same, but undetected samples are imputed by the cohort median
  det    detection rate
Cell lines enter only through ``guide`` (a marker list derived from the cell lines without looking at patients).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .meta import LINEAGES

DEFAULT_MEMBERS = tuple((f, s) for f in ('mean', 'mpos0', 'mposI') for s in ('all', 'guide'))


def sample_features(X: pd.DataFrame, Xt: pd.DataFrame, obs: pd.DataFrame, kinds=('mean', 'mpos0', 'mposI')) -> dict[str, pd.DataFrame]:
    """Sample x feature tables from the raw (X) and log-transformed (Xt) cell matrices."""
    g = obs['sample'].to_numpy()
    out: dict[str, pd.DataFrame] = {}
    pos = Xt.where(Xt > 0).groupby(g).mean()
    if 'mean' in kinds:
        out['mean'] = Xt.groupby(g).mean()
    if 'mpos0' in kinds:
        out['mpos0'] = pos.fillna(0.0)
    if 'mposI' in kinds:
        out['mposI'] = pos.fillna(pos.median())
    if 'det' in kinds:
        out['det'] = (X > 0).groupby(g).mean()
    return out


def _columns(F: pd.DataFrame, subset: str, guide) -> list[str]:
    if subset == 'all' or guide is None:
        return list(F.columns)
    cols = [c for c in guide if c in F.columns]
    return cols if len(cols) >= 3 else list(F.columns)


def _fit_member(F: pd.DataFrame, y: pd.Series, k_grid, C_grid, seed: int, inner_splits: int, inner_repeats: int) -> GridSearchCV:
    pipe = Pipeline([('sc', StandardScaler()), ('sel', SelectKBest(f_classif)),
                     ('clf', LogisticRegression(max_iter=5000, class_weight='balanced'))])
    grid = {'sel__k': [k for k in k_grid if k == 'all' or k <= F.shape[1]], 'clf__C': list(C_grid)}
    cv = RepeatedStratifiedKFold(n_splits=int(min(inner_splits, y.value_counts().min())), n_repeats=inner_repeats, random_state=seed)
    gs = GridSearchCV(pipe, grid, scoring='balanced_accuracy', cv=cv, refit=True)
    gs.fit(F.to_numpy(float), y.to_numpy())
    return gs


@dataclass
class NestedCV:
    samples: pd.DataFrame              # per held-out patient: true, pred, probabilities, correct, diagnosis_en
    confusion: pd.DataFrame
    metrics: dict
    members: pd.DataFrame              # balanced accuracy of every member alone
    stability: pd.DataFrame            # feature selection frequency across the outer folds (per member + mean)
    null: np.ndarray = field(default_factory=lambda: np.array([]))


def nested_cv(
    feats: dict[str, pd.DataFrame],
    ann: pd.DataFrame,
    members=DEFAULT_MEMBERS,
    guide: list[str] | None = None,
    lineages=LINEAGES,
    seeds=(0, 1, 2),
    k_grid=(10, 20, 40, 'all'),
    C_grid=(0.003, 0.01, 0.03, 0.1, 1.0),
    inner_splits: int = 5,
    inner_repeats: int = 2,
    n_jobs: int = -1,
    labels: pd.Series | None = None,
) -> NestedCV:
    """Leave-one-patient-out with inner tuning, repeated over ``seeds`` (inner-CV randomness), ensembled over ``members``.

    members: list of (representation, 'all' | 'guide'); 'guide' restricts to the cell-line marker list ``guide``.
    ann: sample annotation (cohort / lineage / diagnosis_en); the evaluated samples are the clinically pure patients.
    labels: override the patient labels (used by the permutation test).
    """
    ps = ann[(ann['cohort'] == 'patient') & ann['lineage'].isin(list(lineages))]
    y = ps['lineage'] if labels is None else labels.loc[ps.index]
    names = list(y.index)

    def one(seed, te):
        tr = [n for n in names if n != te]
        out, sel = {}, {}
        for fname, subset in members:
            F = feats[fname]
            cols = _columns(F, subset, guide)
            gs = _fit_member(F.loc[tr, cols], y.loc[tr], k_grid, C_grid, seed, inner_splits, inner_repeats)
            p = pd.Series(gs.predict_proba(F.loc[[te], cols].to_numpy(float))[0], index=gs.classes_)
            key = f'{fname}|{subset}'
            out[key] = p.reindex(list(lineages), fill_value=0.0)
            sel[key] = pd.Series(gs.best_estimator_.named_steps['sel'].get_support(), index=cols)
        return seed, te, out, sel

    res = Parallel(n_jobs=n_jobs)(delayed(one)(s, te) for s in seeds for te in names)
    keys = [f'{f}|{s}' for f, s in members]

    ens_by_seed, member_by_seed = {}, {}
    for s in seeds:
        rows = [r for r in res if r[0] == s]
        mp = {k: pd.DataFrame({r[1]: r[2][k] for r in rows}).T.loc[names] for k in keys}
        member_by_seed[s] = mp
        ens_by_seed[s] = sum(mp.values()) / len(mp)
    proba = sum(ens_by_seed.values()) / len(seeds)
    pred = proba.idxmax(axis=1)

    seed_bal = [balanced_accuracy_score(y, ens_by_seed[s].idxmax(axis=1)) for s in seeds]
    out = proba.copy()
    out.insert(0, 'true', y)
    out.insert(1, 'pred', pred)
    out['correct'] = out['true'] == out['pred']
    out['diagnosis_en'] = ps['diagnosis_en']
    metrics = {
        'n': len(y), 'acc': float((pred == y).mean()), 'bal_acc': float(balanced_accuracy_score(y, pred)),
        'bal_acc_per_seed_mean': float(np.mean(seed_bal)), 'bal_acc_per_seed_sd': float(np.std(seed_bal)),
        'majority_baseline': float(y.value_counts(normalize=True).max()),
    }
    mem = pd.DataFrame({
        k: {'bal_acc': float(np.mean([balanced_accuracy_score(y, member_by_seed[s][k].idxmax(axis=1)) for s in seeds])),
            'acc': float(np.mean([(member_by_seed[s][k].idxmax(axis=1) == y).mean() for s in seeds]))}
        for k in keys}).T
    stab = {}
    for k in keys:
        frames = [r[3][k] for r in res if r[0] == seeds[0]]
        stab[k] = pd.concat(frames, axis=1).fillna(False).astype(float).mean(axis=1)
    stability = pd.DataFrame(stab)
    stability['mean'] = stability.mean(axis=1)
    conf = pd.crosstab(y, pred).reindex(index=list(lineages), columns=list(lineages), fill_value=0)
    return NestedCV(out, conf, metrics, mem, stability.sort_values('mean', ascending=False))


def permutation_test(feats, ann, members=DEFAULT_MEMBERS, guide=None, n_perm: int = 50, seed: int = 0, lineages=LINEAGES,
                     observed: float | None = None, **kw) -> dict:
    """Shuffle the patient labels and repeat the *whole* nested procedure -> null of the balanced accuracy."""
    ps = ann[(ann['cohort'] == 'patient') & ann['lineage'].isin(list(lineages))]
    rng = np.random.default_rng(seed)
    if observed is None:
        observed = nested_cv(feats, ann, members, guide, lineages, seeds=(seed,), **kw).metrics['bal_acc']
    null = []
    for _ in range(int(n_perm)):
        lab = pd.Series(rng.permutation(ps['lineage'].to_numpy()), index=ps.index)
        r = nested_cv(feats, ann, members, guide, lineages, seeds=(seed,), labels=lab, **kw)
        null.append(r.metrics['bal_acc'])
    null = np.array(null)
    return {'null': null, 'observed': observed, 'null_mean': float(null.mean()), 'null_q95': float(np.quantile(null, 0.95)),
            'p': float((np.sum(null >= observed) + 1) / (len(null) + 1))}


@dataclass
class EnsembleModel:
    members: list                 # [(key, columns, fitted pipeline, best_params)]
    classes: list[str]

    def predict_proba(self, feats: dict[str, pd.DataFrame], index) -> pd.DataFrame:
        acc = 0
        for key, cols, est, _ in self.members:
            F = feats[key.split('|')[0]].loc[index, cols]
            p = pd.DataFrame(est.predict_proba(F.to_numpy(float)), index=index, columns=est.classes_)
            acc = acc + p.reindex(columns=self.classes, fill_value=0.0)
        return acc / len(self.members)

    def params(self) -> pd.DataFrame:
        return pd.DataFrame({key: {**p, 'n_columns': len(cols)} for key, cols, _, p in self.members}).T

    def coefficients(self) -> pd.DataFrame:
        """Standardised LR coefficients averaged over the members that selected the feature (0 elsewhere)."""
        tot: dict[str, np.ndarray] = {}
        cnt: dict[str, int] = {}
        for key, cols, est, _ in self.members:
            sel = est.named_steps['sel'].get_support()
            coef = est.named_steps['clf'].coef_
            cls = list(est.named_steps['clf'].classes_)
            if coef.shape[0] == 1:                       # binary guard
                coef = np.vstack([-coef[0], coef[0]])
            m = pd.DataFrame(coef.T, index=np.array(cols)[sel], columns=cls).reindex(columns=self.classes, fill_value=0.0)
            for f, row in m.iterrows():
                tot[f] = tot.get(f, 0) + row.to_numpy()
                cnt[f] = cnt.get(f, 0) + 1
        out = pd.DataFrame({f: v / len(self.members) for f, v in tot.items()}, index=self.classes).T
        out['n_members'] = pd.Series(cnt)
        out['max_abs'] = out[self.classes].abs().max(axis=1)
        return out.sort_values('max_abs', ascending=False)


def fit_ensemble(feats, ann, members=DEFAULT_MEMBERS, guide=None, lineages=LINEAGES, seed: int = 0,
                 k_grid=(10, 20, 40, 'all'), C_grid=(0.003, 0.01, 0.03, 0.1, 1.0), inner_splits: int = 5,
                 inner_repeats: int = 2) -> EnsembleModel:
    """Fit every member on all clinically pure patients (inner CV picks k and C)."""
    ps = ann[(ann['cohort'] == 'patient') & ann['lineage'].isin(list(lineages))]
    y = ps['lineage']
    fitted = []
    for fname, subset in members:
        F = feats[fname]
        cols = _columns(F, subset, guide)
        gs = _fit_member(F.loc[y.index, cols], y, k_grid, C_grid, seed, inner_splits, inner_repeats)
        fitted.append((f'{fname}|{subset}', cols, gs.best_estimator_, gs.best_params_))
    return EnsembleModel(fitted, list(lineages))


def predict_samples(model: EnsembleModel, feats, ann: pd.DataFrame, cohorts=('patient', 'healthy', 'resistant', 'unknown')) -> pd.DataFrame:
    idx = ann.index[ann['cohort'].isin(list(cohorts))]
    proba = model.predict_proba(feats, idx)
    out = ann.loc[idx, ['cohort', 'lineage', 'diagnosis_en', 'n_cells']].join(proba)
    out.insert(0, 'pred', proba.idxmax(axis=1))
    return out
