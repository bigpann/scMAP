"""Lineage-common marker metabolites found from cell lines.

Unit of replication = cell line (pseudobulk), never the single cell. A metabolite is a
*common* marker of lineage L when
  1. its pseudobulk difference L vs the other lineages is large (``delta``, lineages weighted equally),
  2. every / most cell lines of L separate from all other-lineage cells in the same direction
     (per-line cell-level AUC -> ``auc_dir_median``, ``auc_dir_min``, ``consistency``),
  3. it stays among the top-k when any single cell line is left out (``stability``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, mannwhitneyu, rankdata

from .meta import LINEAGES


@dataclass
class MarkerResult:
    table: pd.DataFrame                    # long: lineage x feature statistics
    auc: pd.DataFrame                      # cell line x feature : AUC (line vs all other-lineage cells)
    pseudobulk: pd.DataFrame               # cell line x feature : mean of transformed values
    detect: pd.DataFrame                   # cell line x feature : detection rate
    line_lineage: pd.Series                # cell line -> lineage
    markers: dict = field(default_factory=dict)   # lineage -> {'up': [...], 'down': [...]}

    def feature_set(self, lineages=None, kinds=('up', 'down')) -> list[str]:
        out: list[str] = []
        for lin in (lineages or self.markers.keys()):
            for k in kinds:
                out += [f for f in self.markers.get(lin, {}).get(k, []) if f not in out]
        return out


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return out


def _auc_vs_rest(XA: np.ndarray, XB: np.ndarray) -> np.ndarray:
    nA, nB = len(XA), len(XB)
    ranks = rankdata(np.vstack([XA, XB]), axis=0)
    return (ranks[:nA].sum(axis=0) - nA * (nA + 1) / 2.0) / (nA * nB)


def _lineage_delta(pb: np.ndarray, lin: np.ndarray, lineages, keep: np.ndarray) -> dict[str, np.ndarray]:
    """delta_L = mean(L lines) - mean over other lineages of (their line means)."""
    means = {}
    for L in lineages:
        sel = keep & (lin == L)
        if sel.any():
            means[L] = pb[sel].mean(axis=0)
    out = {}
    for L, m in means.items():
        others = [v for k, v in means.items() if k != L]
        if others:
            out[L] = m - np.mean(others, axis=0)
    return out


def lineage_markers(
    Xt: pd.DataFrame,
    obs: pd.DataFrame,
    lineages=LINEAGES,
    cohort: str = 'cell_line',
    features: list[str] | None = None,
    max_cells_per_line: int = 300,
    top_k: int = 40,
    min_auc: float = 0.6,
    min_consistency: float = 0.8,
    min_stability: float = 0.8,
    min_delta: float = 0.0,
    max_markers: int = 30,
    seed: int = 0,
) -> MarkerResult:
    """Find common marker metabolites per lineage (see module docstring). ``Xt`` is the transformed matrix."""
    rng = np.random.default_rng(seed)
    sel = ((obs['cohort'] == cohort) & obs['lineage'].isin(list(lineages))).to_numpy()
    X = Xt.loc[sel] if features is None else Xt.loc[sel, features]
    o = obs.loc[sel]
    feats = list(X.columns)
    sample = o['sample'].to_numpy()

    pb = X.groupby(sample).mean()
    det = (X > 0).groupby(sample).mean()
    line_lineage = o.drop_duplicates('sample').set_index('sample')['lineage'].loc[pb.index]
    lin = line_lineage.to_numpy()
    pb_arr = pb.to_numpy()
    lines = list(pb.index)
    present = [L for L in lineages if (lin == L).any()]

    # capped cell index per line (for AUC)
    arr = X.to_numpy(dtype=float)
    cell_idx = {}
    for s in lines:
        idx = np.flatnonzero(sample == s)
        if len(idx) > max_cells_per_line:
            idx = np.sort(rng.choice(idx, size=max_cells_per_line, replace=False))
        cell_idx[s] = idx

    auc = np.zeros((len(lines), len(feats)))
    for i, s in enumerate(lines):
        other = np.concatenate([cell_idx[t] for t, tl in zip(lines, lin) if tl != lin[i]])
        auc[i] = _auc_vs_rest(arr[cell_idx[s]], arr[other])

    full_delta = _lineage_delta(pb_arr, lin, present, np.ones(len(lines), dtype=bool))

    # leave-one-line-out stability of the top-k sets
    k = min(int(top_k), len(feats))
    hits = {L: np.zeros(len(feats)) for L in present}
    for j in range(len(lines)):
        keep = np.ones(len(lines), dtype=bool)
        keep[j] = False
        d = _lineage_delta(pb_arr, lin, present, keep)
        for L, dl in d.items():
            order = np.argsort(dl)
            up = np.zeros(len(feats), dtype=bool)
            dn = np.zeros(len(feats), dtype=bool)
            up[order[::-1][:k]] = True
            dn[order[:k]] = True
            up &= dl > 0
            dn &= dl < 0
            full_up = full_delta[L] >= 0
            hits[L] += np.where(full_up, up, dn)
    n_runs = len(lines)

    rows = []
    for L in present:
        is_L = lin == L
        delta = full_delta[L]
        direction = np.where(delta >= 0, 1, -1)
        auc_dir = np.where(direction[None, :] > 0, auc[is_L], 1.0 - auc[is_L])
        if is_L.sum() >= 2 and (~is_L).sum() >= 2:
            p = np.nan_to_num(mannwhitneyu(pb_arr[is_L], pb_arr[~is_L], axis=0, alternative='two-sided').pvalue, nan=1.0)
        else:
            p = np.ones(len(feats))
        det_delta = det.to_numpy()[is_L].mean(axis=0) - det.to_numpy()[~is_L].mean(axis=0)
        t = pd.DataFrame({
            'lineage': L, 'feature': feats, 'n_lines': int(is_L.sum()),
            'delta': delta, 'detect_delta': det_delta, 'direction': direction,
            'p_mwu': p, 'fdr': bh_fdr(p),
            'auc_dir_median': np.median(auc_dir, axis=0),
            'auc_dir_min': auc_dir.min(axis=0),
            'consistency': (auc_dir >= min_auc).mean(axis=0),
            'stability': hits[L] / n_runs,
        })
        t['score'] = t['auc_dir_median'] * t['consistency'] * t['stability']
        t['is_marker'] = ((t['consistency'] >= min_consistency) & (t['auc_dir_median'] >= min_auc)
                          & (t['stability'] >= min_stability) & (t['delta'].abs() >= min_delta))
        rows.append(t)
    table = pd.concat(rows, ignore_index=True)

    markers = {}
    for L in present:
        t = table[(table['lineage'] == L) & table['is_marker']].sort_values('score', ascending=False)
        markers[L] = {
            'up': t.loc[t['direction'] > 0, 'feature'].head(max_markers).tolist(),
            'down': t.loc[t['direction'] < 0, 'feature'].head(max_markers).tolist(),
        }
    table = table.sort_values(['lineage', 'is_marker', 'score'], ascending=[True, False, False]).reset_index(drop=True)
    return MarkerResult(table=table, auc=pd.DataFrame(auc, index=lines, columns=feats), pseudobulk=pb,
                        detect=det, line_lineage=line_lineage, markers=markers)


def annotate_features(features, lipid_csv: str | Path, tol: float = 0.002) -> pd.DataFrame:
    """Nearest theoretical m/z in the lipid list -> name, adduct, lipid class (blank if no match within ``tol``)."""
    ref = pd.read_csv(lipid_csv)
    mz_col = 'Theoretical mass, m/z' if 'Theoretical mass, m/z' in ref.columns else ref.columns[3]
    name_col = 'Metabolites assignment' if 'Metabolites assignment' in ref.columns else ref.columns[1]
    add_col = 'Formula' if 'Formula' in ref.columns else ref.columns[4]
    ref_mz = pd.to_numeric(ref[mz_col], errors='coerce').to_numpy()
    out = []
    for f in features:
        v = float(f)
        d = np.abs(ref_mz - v)
        j = int(np.nanargmin(d))
        if d[j] <= tol:
            name = str(ref.iloc[j][name_col])
            m = re.match(r'^([^(]+)\(', name)
            out.append((str(f), name, str(ref.iloc[j][add_col]), (m.group(1) if m else name.split()[0]).strip()))
        else:
            out.append((str(f), '', '', ''))
    return pd.DataFrame(out, columns=['feature', 'annotation', 'adduct', 'lipid_class']).set_index('feature')


def class_enrichment(markers: dict, annotation: pd.DataFrame, background: list[str]) -> pd.DataFrame:
    """Hypergeometric enrichment of lipid classes among the up / down markers of every lineage."""
    cls = annotation['lipid_class'].replace('', np.nan)
    bg = [f for f in background if isinstance(cls.get(f), str)]
    N = len(bg)
    rows = []
    for L, d in markers.items():
        for kind, feats in d.items():
            sel = [f for f in feats if f in set(bg)]
            n = len(sel)
            if n == 0:
                continue
            for c in sorted(set(cls.loc[bg])):
                K = int((cls.loc[bg] == c).sum())
                x = int((cls.loc[sel] == c).sum())
                rows.append((L, kind, c, x, n, K, N, hypergeom.sf(x - 1, N, K, n)))
    out = pd.DataFrame(rows, columns=['lineage', 'kind', 'lipid_class', 'hits', 'n_markers', 'class_size', 'n_annotated', 'p'])
    if not out.empty:
        out['fdr'] = bh_fdr(out['p'].to_numpy())
        out = out.sort_values('p').reset_index(drop=True)
    return out


def concordance(cl: MarkerResult, pt: MarkerResult) -> pd.DataFrame:
    """Do the lineage effects seen in cell lines point the same way in patients?

    spearman_delta   : rank correlation of the lineage-vs-others difference over all features
    sign_agree_all   : fraction of features with the same sign
    sign_agree_cl_markers : same, restricted to the cell-line markers
    overlap          : markers found in both (patient markers come from ``lineage_markers(cohort='patient')``)
    """
    from scipy.stats import spearmanr
    rows = []
    for L in cl.markers:
        a = cl.table[cl.table['lineage'] == L].set_index('feature')
        b = pt.table[pt.table['lineage'] == L].set_index('feature') if (pt.table['lineage'] == L).any() else None
        if b is None:
            continue
        common = a.index.intersection(b.index)
        da, db = a.loc[common, 'delta'], b.loc[common, 'delta']
        cl_mk = [f for k in ('up', 'down') for f in cl.markers[L][k] if f in common]
        pt_mk = [f for k in ('up', 'down') for f in pt.markers.get(L, {}).get(k, []) if f in common]
        rows.append({
            'lineage': L, 'n_features': len(common),
            'spearman_delta': float(spearmanr(da, db)[0]),
            'sign_agree_all': float((np.sign(da) == np.sign(db)).mean()),
            'n_cl_markers': len(cl_mk),
            'sign_agree_cl_markers': float((np.sign(da.loc[cl_mk]) == np.sign(db.loc[cl_mk])).mean()) if cl_mk else np.nan,
            'n_patient_markers': len(pt_mk), 'overlap': len(set(cl_mk) & set(pt_mk)),
        })
    return pd.DataFrame(rows).set_index('lineage')
