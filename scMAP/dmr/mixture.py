"""Mixed-phenotype (MPAL) decomposition: learn from PURE patients, estimate which lineages a mixed patient is made of.

Why sample level and not cell level
  The mean of log1p over the cells of a mixed sample is (up to sampling noise) EXACTLY the proportion-weighted mean of the
  profiles of its components, so a linear mixing model is the natural description. A cell-level "classify and count" approach
  was tried first and does not work here: whole pure patients (not single cells) shift to another class (patient effect),
  so cell fractions say little about mixture proportions.

Method
  1. Pure patients -> per-lineage reference profile (mean of patient pseudobulks, patients weigh the same), on the k most
     discriminative metabolites (ANOVA F, selected on the training patients only), z-scored with training statistics.
  2. A query sample's profile is explained as  z ~ sum_l p_l * c_l  with p >= 0, sum p = 1 (constrained NNLS).
     residual = how much of the sample the three lineages cannot explain (healthy cells, resistant clones ...).
  3. Validation that does not need any mixed patient: synthetic mixtures of cells of two pure patients of different
     lineages at known ratios, references learned WITHOUT those two patients; k is chosen on this criterion.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import nnls
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression, Ridge

from .meta import LINEAGES

# components expected from the diagnosis label (English)
EXPECTED = {
    'AML': ('Myeloid',), 'T-ALL': ('T',), 'T-ALL/ETP': ('T',), 'B-ALL': ('B',),
    'MPAL-B/My': ('B', 'Myeloid'), 'MPAL-T/My': ('T', 'Myeloid'),
}


SPEC = (40, 'ridge', 100.0)
DEFAULT_GRID = tuple((k, m, p) for k in (20, 40, 80, 'all')
                     for m, ps in (('ridge', (30.0, 300.0, 3000.0)), ('lr', (0.003, 0.03)), ('nnls', (10.0,))) for p in ps)


# --------------------------------------------------------------------------- reference + unmixing
def _simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of v onto the probability simplex."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1
    ind = np.arange(1, len(v) + 1)
    rho = ind[u - css / ind > 0][-1]
    return np.maximum(v - css[rho - 1] / rho, 0)


class Unmixer:
    """Reference learned from pure samples; proportions of the lineages in a query sample.

    method 'nnls' : lineage reference profiles + constrained NNLS (param = weight of the sum-to-one row)
           'ridge': multi-output ridge regression onto one-hot lineage targets, projected to the simplex (param = alpha)
           'lr'   : multinomial logistic regression probabilities (param = C)
    The k most discriminative features (ANOVA F on the training samples only) are z-scored and used.
    """

    def __init__(self, k: int | str = 40, method: str = 'ridge', param: float = 100.0, lineages=LINEAGES):
        self.k, self.method, self.param, self.lineages = k, method, param, list(lineages)

    def fit(self, F: pd.DataFrame, y: pd.Series) -> 'Unmixer':
        mu, sd = F.mean(), F.std().replace(0, np.nan)
        keep = sd.dropna().index
        Z = (F[keep] - mu[keep]) / sd[keep]
        f, _ = f_classif(Z.to_numpy(), y.to_numpy())
        f = pd.Series(np.nan_to_num(f), index=keep).sort_values(ascending=False)
        cols = list(f.index if self.k == 'all' else f.index[: int(self.k)])
        self.mu, self.sd, self.cols, self.f = mu[cols], sd[cols], cols, f[cols]
        Zs = Z[cols].to_numpy()
        yy = y.to_numpy()
        w = pd.Series(yy).map(1.0 / pd.Series(yy).value_counts()).to_numpy()
        w = w * len(w) / w.sum()
        self.C = pd.DataFrame(Zs, columns=cols).groupby(yy).mean().reindex(self.lineages)
        if self.method == 'ridge':
            T = np.array([[1.0 if l == c else 0.0 for l in self.lineages] for c in yy])
            self.model = Ridge(alpha=self.param).fit(Zs, T, sample_weight=w)
        elif self.method == 'lr':
            self.model = LogisticRegression(C=self.param, max_iter=5000, class_weight='balanced').fit(Zs, yy)
        elif self.method != 'nnls':
            raise ValueError(self.method)
        return self

    def _z(self, F: pd.DataFrame) -> pd.DataFrame:
        return (F[self.cols] - self.mu) / self.sd

    def predict(self, F: pd.DataFrame) -> pd.DataFrame:
        """Proportions (rows sum to 1) with columns = lineages."""
        Z = self._z(F).to_numpy(float)
        if self.method == 'ridge':
            P = np.vstack([_simplex(r) for r in self.model.predict(Z)])
        elif self.method == 'lr':
            P = pd.DataFrame(self.model.predict_proba(Z), columns=self.model.classes_).reindex(columns=self.lineages).to_numpy()
        else:
            A = np.vstack([self.C.to_numpy().T, self.param * np.ones((1, len(self.lineages)))])
            P = []
            for z in Z:
                p, _ = nnls(A, np.concatenate([z, [self.param]]))
                P.append(p / p.sum() if p.sum() > 0 else p)
            P = np.array(P)
        df = pd.DataFrame(P, index=F.index, columns=self.lineages)
        rec = P @ self.C.to_numpy()
        df['residual'] = np.linalg.norm(Z - rec, axis=1) / (np.linalg.norm(Z, axis=1) + 1e-9)
        return df

# --------------------------------------------------------------------------- helpers
def pure_samples(ann: pd.DataFrame, lineages=LINEAGES) -> pd.Series:
    m = (ann['cohort'] == 'patient') & ann['lineage'].isin(list(lineages))
    return ann.loc[m, 'lineage']


def _cells_by_sample(Xt: pd.DataFrame, obs: pd.DataFrame, samples) -> dict[str, np.ndarray]:
    smp = obs['sample'].to_numpy()
    A = Xt.to_numpy(float)
    return {s: A[smp == s] for s in samples}


def lopo_unmix(F: pd.DataFrame, y: pd.Series, spec=None, lineages=LINEAGES) -> pd.DataFrame:
    """Leave-one-patient-out proportions of every pure patient."""
    rows = []
    for s in y.index:
        tr = y.index.drop(s)
        rows.append(Unmixer(*(spec or SPEC), lineages=lineages).fit(F.loc[tr], y[tr]).predict(F.loc[[s]]))
    return pd.concat(rows)


# --------------------------------------------------------------------------- synthetic validation
def _pair_job(a, b, la, lb, ca, cb, F, y, ratios, n_cells, n_rep, spec, lineages, seed):
    rng = np.random.default_rng(seed)
    tr = y.index.drop([a, b])
    um = Unmixer(*spec, lineages=lineages).fit(F.loc[tr], y[tr])
    rows, mixes = [], []
    for r in ratios:
        for rep in range(n_rep):
            nb = int(round(r * n_cells))
            ma = ca[rng.integers(0, len(ca), n_cells - nb)].mean(0)
            mb = cb[rng.integers(0, len(cb), nb)].mean(0) if nb else 0 * ma
            mixes.append((r, rep, (n_cells - nb) / n_cells * ma + nb / n_cells * mb))
    Fm = pd.DataFrame(np.vstack([m for _, _, m in mixes]), columns=F.columns)
    est = um.predict(Fm)
    for i, (r, rep, _) in enumerate(mixes):
        truth = {l: 0.0 for l in lineages}
        truth[la] += 1 - r
        truth[lb] += r
        e = est.iloc[i]
        row = {'a': a, 'b': b, 'lin_a': la, 'lin_b': lb, 'ratio_b': r, 'residual': e['residual'], 'spec': str(spec)}
        row.update({f'true_{l}': truth[l] for l in lineages})
        row.update({f'est_{l}': e[l] for l in lineages})
        row['abs_err'] = 0.5 * sum(abs(e[l] - truth[l]) for l in lineages)
        row['top2_ok'] = set(est.loc[est.index[i], list(lineages)].sort_values(ascending=False).index[:2]) == {la, lb}
        rows.append(row)
    return rows


def synthetic_validation(Xt: pd.DataFrame, obs: pd.DataFrame, F: pd.DataFrame, y: pd.Series, spec=None,
                         ratios=(0.1, 0.25, 0.5, 0.75, 0.9), n_cells: int = 300, n_pairs: int | None = 150, n_rep: int = 2,
                         seed: int = 0, lineages=LINEAGES, n_jobs: int = -1, cells=None) -> pd.DataFrame:
    """Mix cells of pure patient a (lineage la) and b (lb > la alphabetically) at known ratio (ratio_b = share of b)."""
    rng = np.random.default_rng(seed)
    cells = cells or _cells_by_sample(Xt, obs, y.index)
    pairs = [(a, b) for a in y.index for b in y.index if y[a] < y[b]]
    if n_pairs and len(pairs) > n_pairs:
        pairs = [pairs[i] for i in rng.choice(len(pairs), n_pairs, replace=False)]
    res = Parallel(n_jobs=n_jobs)(delayed(_pair_job)(a, b, y[a], y[b], cells[a], cells[b], F, y, ratios, n_cells, n_rep, spec or SPEC, lineages, seed + i)
                                  for i, (a, b) in enumerate(pairs))
    return pd.DataFrame([r for rows in res for r in rows])


def summarize_validation(syn: pd.DataFrame) -> pd.DataFrame:
    g = syn.groupby('ratio_b')
    return pd.DataFrame({'n': g.size(), 'mean_total_error': g['abs_err'].mean(), 'top2_recovered': g['top2_ok'].mean(),
                         'mean_residual': g['residual'].mean()})


def choose_spec(Xt, obs, F, y, grid=None, lineages=LINEAGES, **kw) -> tuple:
    """Pick (k, method, param) by the synthetic-mixture error (only pure patients are used). Returns (spec, table)."""
    grid = grid or DEFAULT_GRID
    cells = _cells_by_sample(Xt, obs, y.index)
    rows = []
    for spec in grid:
        syn = synthetic_validation(Xt, obs, F, y, spec=spec, lineages=lineages, cells=cells, **kw)
        lo = lopo_unmix(F, y, spec, lineages)
        hit = pd.Series((lo[list(lineages)].idxmax(axis=1) == y.loc[lo.index]).to_numpy(), index=lo.index)
        rows.append({'k': spec[0], 'method': spec[1], 'param': spec[2], 'synthetic_error': syn['abs_err'].mean(), 'synthetic_top2': syn['top2_ok'].mean(),
                     'pure_lopo_acc': hit.mean(), 'pure_lopo_bal_acc': hit.groupby(y).mean().mean()})
    tab = pd.DataFrame(rows)
    best = tab.loc[tab['synthetic_error'].astype(float).idxmin()]
    return (best['k'], best['method'], best['param']), tab

# --------------------------------------------------------------------------- query samples
def describe(p: pd.Series, min_frac: float = 0.10) -> str:
    q = p[p >= min_frac].sort_values(ascending=False)
    return ' + '.join(f'{k} {v:.0%}' for k, v in q.items())


def decompose(F: pd.DataFrame, ann: pd.DataFrame, spec=None, lineages=LINEAGES, min_frac: float = 0.15):
    """Pure patients: leave-one-patient-out proportions. Every other sample: reference learned from all pure patients.
    F = sample x feature table (mean of log1p), ann = sample annotation (cohort, lineage, diagnosis_en, n_cells)."""
    lin = list(lineages)
    y = pure_samples(ann, lineages)
    um = Unmixer(*(spec or SPEC), lineages=lineages).fit(F.loc[y.index], y)
    est_other = um.predict(F.loc[ann.index.drop(y.index)])
    est_pure = lopo_unmix(F, y, spec, lineages)
    est = pd.concat([est_pure, est_other]).loc[ann.index]
    tab = ann[['cohort', 'lineage', 'diagnosis_en', 'n_cells']].join(est.add_prefix('est_', axis=1).rename(columns={'est_residual': 'residual'}))
    tab['heldout'] = tab.index.isin(y.index)
    tab['composition'] = [describe(est.loc[s, lin], min_frac) for s in tab.index]
    tab['top1'] = est[lin].idxmax(axis=1)
    tab['expected'] = tab['diagnosis_en'].map(lambda d: '+'.join(EXPECTED.get(d, ())) if isinstance(d, str) else '')
    comp = [set(c for c in lin if est.loc[s, c] >= min_frac) for s in tab.index]
    exp = tab['diagnosis_en'].map(lambda d: set(EXPECTED.get(d, ())))
    tab['covers_expected'] = [bool(e) and e <= c for e, c in zip(exp, comp)]
    tab['exact_expected'] = [bool(e) and e == c for e, c in zip(exp, comp)]
    tab['components'] = ['+'.join(sorted(c)) for c in comp]
    top2 = [set(est.loc[s, lin].sort_values(ascending=False).index[:2]) for s in tab.index]
    tab['top2'] = ['+'.join(sorted(c)) for c in top2]
    tab['expected_in_top2'] = [bool(e) and e <= c for e, c in zip(exp, top2)]
    return tab, um


def summarize_by_diagnosis(tab: pd.DataFrame, lineages=LINEAGES) -> pd.DataFrame:
    cols = [f'est_{k}' for k in lineages]
    g = tab.groupby('diagnosis_en')
    out = g[cols].mean().round(3)
    out.insert(0, 'n', g.size())
    out['residual'] = g['residual'].mean().round(3)
    out['covers_expected'] = g['covers_expected'].mean().round(2)
    out['exact_expected'] = g['exact_expected'].mean().round(2)
    out['expected_in_top2'] = g['expected_in_top2'].mean().round(2)
    return out
