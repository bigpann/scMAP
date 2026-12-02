"""Lineage classifier trained on cell lines, validated by leave-one-cell-line-out."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .diff import lineage_markers
from .meta import LINEAGES
from .preprocess import cap_cells


def balanced_weights(obs: pd.DataFrame) -> np.ndarray:
    """Every lineage has equal total weight; inside a lineage every cell line has equal weight."""
    line = obs['sample']
    n_line = line.map(line.value_counts())
    lines_per_lineage = obs.groupby('lineage')['sample'].nunique()
    w = 1.0 / (n_line * obs['lineage'].map(lines_per_lineage))
    return (w / w.mean()).to_numpy()


@dataclass
class Classifier:
    model: object
    features: list[str]
    classes: list[str]
    kind: str

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        p = self.model.predict_proba(X[self.features].to_numpy(dtype=float))
        return pd.DataFrame(p, index=X.index, columns=self.classes)

    def coefficients(self) -> pd.DataFrame | None:
        """Feature weights (logreg coefficients on standardized features / RF importances)."""
        if self.kind == 'logreg':
            coef = self.model[-1].coef_
            return pd.DataFrame(coef.T, index=self.features, columns=self.classes)
        imp = self.model.feature_importances_
        return pd.DataFrame({'importance': imp}, index=self.features)


def fit_classifier(Xt: pd.DataFrame, obs: pd.DataFrame, features: list[str], model: str = 'logreg',
                   C: float = 0.1, n_estimators: int = 300, seed: int = 0) -> Classifier:
    y = obs['lineage'].to_numpy()
    w = balanced_weights(obs)
    X = Xt[features].to_numpy(dtype=float)
    if model == 'logreg':
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        clf.fit(X, y, logisticregression__sample_weight=w)
    elif model == 'rf':
        clf = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=5, n_jobs=-1, random_state=seed)
        clf.fit(X, y, sample_weight=w)
    else:
        raise ValueError("model must be 'logreg' or 'rf'")
    classes = list(clf.classes_) if model == 'rf' else list(clf[-1].classes_)
    return Classifier(clf, list(features), classes, model)


@dataclass
class CVResult:
    cell_proba: pd.DataFrame
    line_table: pd.DataFrame
    confusion: pd.DataFrame
    metrics: dict
    fold_features: dict = field(default_factory=dict)


def leave_one_line_out(
    Xt: pd.DataFrame,
    obs: pd.DataFrame,
    features: list[str] | None = None,
    feature_mode: str = 'all',
    marker_kwargs: dict | None = None,
    model: str = 'logreg',
    C: float = 0.1,
    lineages=LINEAGES,
    cohort: str = 'cell_line',
    max_cells_per_line: int = 300,
    seed: int = 0,
) -> CVResult:
    """Hold out one cell line at a time, train on the others, predict the held-out cells.

    feature_mode: 'all'     -> use ``features`` (or every column)
                  'markers' -> re-derive the lineage markers inside every training fold (no leakage)
    """
    sel = ((obs['cohort'] == cohort) & obs['lineage'].isin(list(lineages))).to_numpy()
    X, o = Xt.loc[sel], obs.loc[sel]
    base_feats = list(features) if features is not None else list(X.columns)
    lines = list(o['sample'].unique())
    parts, fold_features = [], {}
    for s in lines:
        test = (o['sample'] == s).to_numpy()
        tr_o = o.loc[~test]
        tr_o = tr_o.loc[cap_cells(tr_o, max_cells_per_line, seed)]
        tr_X = X.loc[tr_o.index]
        if feature_mode == 'markers':
            kw = dict(max_cells_per_line=max_cells_per_line, seed=seed)
            kw.update(marker_kwargs or {})
            res = lineage_markers(tr_X, tr_o, lineages=lineages, cohort=cohort, features=base_feats, **kw)
            feats = res.feature_set()
            if len(feats) < 5:
                top = res.table.sort_values('score', ascending=False).drop_duplicates('feature')
                feats = top['feature'].head(20).tolist()
        else:
            feats = base_feats
        fold_features[s] = feats
        clf = fit_classifier(tr_X, tr_o, feats, model=model, C=C, seed=seed)
        parts.append(clf.predict_proba(X.loc[test]).reindex(columns=list(lineages), fill_value=0.0))
    proba = pd.concat(parts).loc[o.index]
    cell_pred = proba.idxmax(axis=1)

    line_p = proba.groupby(o['sample'].to_numpy()).mean()
    truth = o.drop_duplicates('sample').set_index('sample')['lineage'].loc[line_p.index]
    line_table = line_p.copy()
    line_table.insert(0, 'true', truth)
    line_table.insert(1, 'pred', line_p.idxmax(axis=1))
    line_table['correct'] = line_table['true'] == line_table['pred']
    line_table['cell_acc'] = (cell_pred == o['lineage']).groupby(o['sample'].to_numpy()).mean().loc[line_p.index]
    line_table['lineage'] = truth
    confusion = pd.crosstab(line_table['true'], line_table['pred']).reindex(index=list(lineages), columns=list(lineages), fill_value=0)
    metrics = {
        'cell_acc': float((cell_pred == o['lineage']).mean()),
        'cell_bal_acc': float(balanced_accuracy_score(o['lineage'], cell_pred)),
        'line_acc': float(line_table['correct'].mean()),
        'line_bal_acc': float(balanced_accuracy_score(line_table['true'], line_table['pred'])),
    }
    return CVResult(proba, line_table.drop(columns='lineage'), confusion, metrics, fold_features)
