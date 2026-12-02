"""Patient-centred lineage classification.

The unit is the patient (pseudobulk of its cells). Cell lines only enter as
  * a feature pre-selection (markers found on cell lines, never touching the patients), and/or
  * extra training samples whose total weight is ``cell_line_weight`` times the patients' total weight
    (0 = cell lines are ignored).
Evaluation is leave-one-patient-out with an optional label-permutation test.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from .classify import Classifier
from .meta import LINEAGES


def _apply_scale(X, mu, sd, clip):
    return np.clip((X - mu) / sd, -clip, clip)


def _class_balanced(y) -> np.ndarray:
    s = pd.Series(np.asarray(y))
    w = 1.0 / s.map(s.value_counts()).to_numpy()
    return w / w.sum()


def _train_arrays(pb, ann, feats, patients, labels, ref, cell_line_weight, clip):
    """Standardise with the *patient* mean/std, optionally append weighted cell-line samples."""
    Xp = pb.loc[patients, feats].to_numpy(float)
    mu, sd = Xp.mean(0), Xp.std(0)
    sd[sd == 0] = 1.0
    X, y, w = Xp, np.asarray(labels), _class_balanced(labels)
    if len(ref) and cell_line_weight > 0:
        yr = ann.loc[ref, 'lineage'].to_numpy()
        X = np.vstack([X, pb.loc[ref, feats].to_numpy(float)])
        y = np.concatenate([y, yr])
        w = np.concatenate([w, cell_line_weight * _class_balanced(yr)])
    w = w * len(w) / w.sum()
    return X, y, w, mu, sd


def _make_model(kind: str, C: float, mu, sd, clip: float, seed: int):
    scaler = FunctionTransformer(_apply_scale, kw_args=dict(mu=mu, sd=sd, clip=clip))
    if kind == 'logreg':
        return make_pipeline(scaler, LogisticRegression(C=C, max_iter=5000)), 'logisticregression'
    if kind == 'rf':
        return make_pipeline(scaler, RandomForestClassifier(300, min_samples_leaf=2, n_jobs=-1, random_state=seed)), 'randomforestclassifier'
    raise ValueError("model must be 'logreg' or 'rf'")


@dataclass
class PatientCV:
    samples: pd.DataFrame          # per held-out patient: true, pred, probabilities, correct
    confusion: pd.DataFrame
    metrics: dict
    null: np.ndarray = field(default_factory=lambda: np.array([]))


def patient_cv(
    pb: pd.DataFrame,
    ann: pd.DataFrame,
    features: list[str] | None = None,
    cell_line_weight: float = 0.0,
    model: str = 'logreg',
    C: float = 0.01,
    lineages=LINEAGES,
    n_perm: int = 0,
    clip: float = 5.0,
    seed: int = 0,
) -> PatientCV:
    """Leave-one-patient-out on the clinically pure patients (AML / B-ALL / T-ALL).

    pb, ann : sample-level matrix / annotation from ``preprocess.pseudobulk``.
    n_perm  : >0 adds a permutation test (patient labels shuffled, whole CV repeated).
    """
    feats = list(features) if features is not None else list(pb.columns)
    patients = ann.index[(ann['cohort'] == 'patient') & ann['lineage'].isin(list(lineages))]
    ref = ann.index[(ann['cohort'] == 'cell_line') & ann['lineage'].isin(list(lineages))] if cell_line_weight > 0 else ann.index[:0]
    truth = ann.loc[patients, 'lineage']

    def run(labels: pd.Series) -> pd.DataFrame:
        rows = []
        for s in patients:
            tr = patients.drop(s)
            X, y, w, mu, sd = _train_arrays(pb, ann, feats, tr, labels.loc[tr].to_numpy(), ref, cell_line_weight, clip)
            clf, step = _make_model(model, C, mu, sd, clip, seed)
            clf.fit(X, y, **{f'{step}__sample_weight': w})
            p = clf.predict_proba(pb.loc[[s], feats].to_numpy(float))[0]
            rows.append(pd.Series(p, index=clf.classes_, name=s))
        return pd.DataFrame(rows).reindex(columns=list(lineages), fill_value=0.0)

    proba = run(truth)
    pred = proba.idxmax(axis=1)
    out = proba.copy()
    out.insert(0, 'true', truth)
    out.insert(1, 'pred', pred)
    out['correct'] = out['true'] == out['pred']
    out['diagnosis_en'] = ann.loc[patients, 'diagnosis_en']
    metrics = {
        'n': int(len(patients)),
        'acc': float(out['correct'].mean()),
        'bal_acc': float(balanced_accuracy_score(truth, pred)),
        'majority_baseline': float(truth.value_counts(normalize=True).max()),
    }
    null = np.array([])
    if n_perm > 0:
        rng = np.random.default_rng(seed)
        null = np.array([
            balanced_accuracy_score(truth, run(pd.Series(rng.permutation(truth.to_numpy()), index=truth.index)).idxmax(axis=1))
            for _ in range(int(n_perm))
        ])
        metrics['perm_null_mean'] = float(null.mean())
        metrics['perm_null_q95'] = float(np.quantile(null, 0.95))
        metrics['perm_p'] = float((np.sum(null >= metrics['bal_acc']) + 1) / (len(null) + 1))
    conf = pd.crosstab(truth, pred).reindex(index=list(lineages), columns=list(lineages), fill_value=0)
    return PatientCV(out, conf, metrics, null)


def fit_patient_classifier(
    pb: pd.DataFrame,
    ann: pd.DataFrame,
    features: list[str] | None = None,
    cell_line_weight: float = 0.0,
    model: str = 'logreg',
    C: float = 0.01,
    lineages=LINEAGES,
    clip: float = 5.0,
    seed: int = 0,
) -> Classifier:
    """Fit on all clinically pure patients (+ weighted cell lines)."""
    feats = list(features) if features is not None else list(pb.columns)
    patients = ann.index[(ann['cohort'] == 'patient') & ann['lineage'].isin(list(lineages))]
    ref = ann.index[(ann['cohort'] == 'cell_line') & ann['lineage'].isin(list(lineages))]
    X, y, w, mu, sd = _train_arrays(pb, ann, feats, patients, ann.loc[patients, 'lineage'].to_numpy(), ref, cell_line_weight, clip)
    clf, step = _make_model(model, C, mu, sd, clip, seed)
    clf.fit(X, y, **{f'{step}__sample_weight': w})
    return Classifier(clf, feats, list(clf.classes_), model)


def merge_cv_scores(final: pd.DataFrame, cv: PatientCV, lineages=LINEAGES) -> pd.DataFrame:
    """Use leave-one-patient-out scores for the pure patients (honest) and the final model for everybody else."""
    out = final.copy()
    out['source'] = 'final model'
    cols = list(lineages)
    out.loc[cv.samples.index, cols] = cv.samples[cols].to_numpy()
    out.loc[cv.samples.index, 'pred'] = cv.samples['pred']
    out.loc[cv.samples.index, 'source'] = 'leave-one-patient-out'
    return out


def predict_samples(clf: Classifier, pb: pd.DataFrame, ann: pd.DataFrame, cohorts=('patient', 'healthy', 'resistant', 'unknown')) -> pd.DataFrame:
    """Probabilities for every sample of the given cohorts (the pure patients get in-sample scores - use patient_cv for them)."""
    idx = ann.index[ann['cohort'].isin(list(cohorts))]
    proba = clf.predict_proba(pb.loc[idx])
    out = ann.loc[idx, ['cohort', 'lineage', 'diagnosis_en', 'n_cells']].join(proba)
    out.insert(0, 'pred', proba.idxmax(axis=1))
    return out
