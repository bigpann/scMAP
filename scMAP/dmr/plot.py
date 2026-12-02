"""All figures of the dmr analysis. Every function returns the figure and optionally saves it."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import matplotlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .meta import LINEAGES

LINEAGE_COLORS = {
    'Myeloid': '#d95f02', 'T': '#1b9e77', 'B': '#7570b3', 'MPAL': '#e7298a',
    'Healthy': '#66a61e', 'Resistant': '#555555', 'Unknown': '#bbbbbb',
}

_preview_saved = ContextVar('dmr_preview_saved', default=False)


@contextmanager
def preview_saved_figures(caption=None):
    """Show notebook figures from their PNG files and release each canvas after saving."""
    token = _preview_saved.set(caption or True)
    try:
        yield
    finally:
        _preview_saved.reset(token)


def _save(fig, save_path):
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        if _preview_saved.get():
            from IPython.display import Image, display

            plt.close(fig)
            caption = _preview_saved.get()
            if callable(caption):
                caption(Path(save_path))
            display(Image(filename=str(save_path), width=round(fig.get_figwidth() * 96)))
    return fig


def _palette(values) -> dict:
    vals = [v for v in pd.unique(pd.Series(values).dropna())]
    if all(v in LINEAGE_COLORS for v in vals):
        return {v: LINEAGE_COLORS[v] for v in vals}
    cmap = plt.get_cmap('tab20' if len(vals) <= 20 else 'gist_ncar')
    return {v: cmap(i / max(len(vals) - 1, 1) if len(vals) > 20 else i % 20) for i, v in enumerate(sorted(map(str, vals)))}


# ----------------------------------------------------------------------------- normalization
def plot_norm_comparison(metrics: pd.DataFrame, save_path=None):
    cols = [c for c in ['within_line_cv', 'sil_cells', 'sil_lines', 'loo_line_bal_acc', 'loo_cell_bal_acc'] if c in metrics]
    fig, axes = plt.subplots(1, len(cols), figsize=(3.2 * len(cols), 3.4))
    for ax, c in zip(np.atleast_1d(axes), cols):
        ax.bar(metrics.index, metrics[c], color=sns.color_palette('Set2', len(metrics)))
        ax.set_title(c + (' (lower=better)' if c == 'within_line_cv' else ''), fontsize=9)
        ax.tick_params(axis='x', rotation=30)
    fig.tight_layout()
    return _save(fig, save_path)


# ----------------------------------------------------------------------------- embeddings
def plot_embedding(emb: pd.DataFrame, obs: pd.DataFrame, color_by=('lineage', 'cohort', 'sample'),
                   point_size: float = 3, save_path=None, title: str = ''):
    cols = list(color_by)
    fig, axes = plt.subplots(1, len(cols), figsize=(6.2 * len(cols), 5.4))
    x, y = emb.columns[:2]
    for ax, c in zip(np.atleast_1d(axes), cols):
        vals = obs.loc[emb.index, c].astype(str).fillna('NA')
        pal = _palette(vals)
        ax.scatter(emb[x], emb[y], c=[pal[v] for v in vals], s=point_size, linewidths=0, rasterized=True)
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.set_title(f'{title} {c}'.strip())
        if len(pal) <= 25:
            handles = [plt.Line2D([], [], marker='o', ls='', color=col, label=str(k), markersize=5) for k, col in pal.items()]
            ax.legend(handles=handles, fontsize=6, loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=False,
                      ncol=2 if len(pal) > 14 else 1)
    fig.tight_layout()
    return _save(fig, save_path)


def plot_cluster_composition(ct: pd.DataFrame, scores: dict | None = None, save_path=None):
    frac = ct.div(ct.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(max(5, 0.5 * len(ct) + 3), 3.8))
    frac.plot(kind='bar', stacked=True, ax=ax, color=[_palette(frac.columns)[c] for c in frac.columns], width=0.85)
    ax.set_ylabel('fraction of cells')
    ax.set_xlabel('cluster')
    ax.legend(loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=7)
    if scores:
        ax.set_title('  '.join(f'{k}={v:.2f}' for k, v in scores.items()))
    fig.tight_layout()
    return _save(fig, save_path)


def plot_explained_variance(pca_result, n: int = 20, save_path=None):
    fig, ax = plt.subplots(figsize=(4, 3))
    ev = pca_result.explained[:n]
    ax.plot(np.arange(1, len(ev) + 1), ev, 'o-')
    ax.set_xlabel('PC')
    ax.set_ylabel('explained variance ratio')
    fig.tight_layout()
    return _save(fig, save_path)


# ----------------------------------------------------------------------------- sample level
def plot_sample_heatmap(pb: pd.DataFrame, ann: pd.DataFrame, features=None, row_color_by='lineage',
                        z_score: bool = True, save_path=None):
    """Clustered heatmap of cell-line (or patient) pseudobulk."""
    data = pb if features is None else pb[list(features)]
    if z_score:
        data = (data - data.mean()) / data.std().replace(0, 1.0)
    pal = _palette(ann.loc[data.index, row_color_by])
    row_colors = ann.loc[data.index, row_color_by].map(pal)
    g = sns.clustermap(data, cmap='vlag', center=0, vmin=-2.5, vmax=2.5, row_colors=row_colors,
                       figsize=(max(8, 0.1 * data.shape[1] + 4), max(5, 0.28 * len(data) + 2)),
                       xticklabels=data.shape[1] <= 80, yticklabels=True, dendrogram_ratio=(0.1, 0.1))
    g.ax_heatmap.set_xlabel('m/z')
    return _save(g.fig, save_path)


def plot_sample_pca(scores: pd.DataFrame, ann: pd.DataFrame, color_by='lineage', save_path=None, explained=None):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    pal = _palette(ann.loc[scores.index, color_by])
    for s, row in scores.iterrows():
        c = pal[ann.loc[s, color_by]]
        ax.scatter(row.iloc[0], row.iloc[1], color=c, s=40)
        ax.annotate(str(s), (row.iloc[0], row.iloc[1]), fontsize=6, xytext=(3, 3), textcoords='offset points')
    lab = ['PC1', 'PC2'] if explained is None else [f'PC{i + 1} ({explained[i] * 100:.0f}%)' for i in range(2)]
    ax.set_xlabel(lab[0])
    ax.set_ylabel(lab[1])
    handles = [plt.Line2D([], [], marker='o', ls='', color=c, label=k) for k, c in pal.items()]
    ax.legend(handles=handles, frameon=False, fontsize=7)
    fig.tight_layout()
    return _save(fig, save_path)


# ----------------------------------------------------------------------------- markers
def plot_volcano(table: pd.DataFrame, lineages=LINEAGES, annotation: pd.DataFrame | None = None,
                 label_top: int = 8, save_path=None):
    """delta (lineage vs rest) against consistency-weighted AUC; markers highlighted."""
    ls = [L for L in lineages if (table['lineage'] == L).any()]
    fig, axes = plt.subplots(1, len(ls), figsize=(4.6 * len(ls), 4.2), squeeze=False)
    for ax, L in zip(axes[0], ls):
        t = table[table['lineage'] == L]
        ax.scatter(t['delta'], t['auc_dir_median'] * np.sign(t['delta'] + 1e-12), s=14, c='#cccccc')
        m = t[t['is_marker']]
        ax.scatter(m['delta'], m['auc_dir_median'] * np.sign(m['delta'] + 1e-12), s=18, c=LINEAGE_COLORS[L])
        for _, r in m.sort_values('score', ascending=False).head(label_top).iterrows():
            lab = r['feature']
            if annotation is not None and annotation.loc[r['feature'], 'annotation']:
                lab = annotation.loc[r['feature'], 'annotation']
            ax.annotate(lab, (r['delta'], r['auc_dir_median'] * np.sign(r['delta'] + 1e-12)), fontsize=6)
        ax.axhline(0, color='k', lw=0.5)
        ax.axvline(0, color='k', lw=0.5)
        ax.set_xlabel('delta (lineage - others, line level)')
        ax.set_ylabel('median per-line AUC (signed)')
        ax.set_title(f'{L}  ({int(m.shape[0])} markers)')
    fig.tight_layout()
    return _save(fig, save_path)


def plot_marker_heatmap(res, lineages=LINEAGES, kinds=('up', 'down'), annotation: pd.DataFrame | None = None,
                        max_per_lineage: int = 20, save_path=None):
    """Cell lines x common-marker features, z-scored, grouped by lineage."""
    feats, spans = [], []
    for L in lineages:
        for k in kinds:
            f = [x for x in res.markers.get(L, {}).get(k, [])[:max_per_lineage] if x not in feats]
            feats += f
    if not feats:
        raise ValueError('No markers to plot; relax the marker thresholds.')
    order = res.line_lineage.sort_values(key=lambda s: s.map({L: i for i, L in enumerate(lineages)})).index
    data = res.pseudobulk.loc[order, feats]
    data = (data - data.mean()) / data.std().replace(0, 1.0)
    labels = [f if annotation is None or not annotation.loc[f, 'annotation'] else f'{f} {annotation.loc[f, "annotation"]}'
              for f in feats]
    fig, ax = plt.subplots(figsize=(max(7, 0.22 * len(feats) + 3), 0.3 * len(order) + 2.5))
    sns.heatmap(data, cmap='vlag', center=0, vmin=-2.5, vmax=2.5, ax=ax, cbar_kws={'shrink': 0.6},
                xticklabels=labels, yticklabels=[f'{s} ({res.line_lineage[s]})' for s in order])
    ax.tick_params(axis='x', labelsize=6, rotation=90)
    ax.set_title('Common markers (z-score of cell-line mean)')
    fig.tight_layout()
    return _save(fig, save_path)


def plot_auc_consistency(res, lineage: str, top_n: int = 25, save_path=None):
    """Per-cell-line AUC of the top markers of one lineage: shows whether every line agrees."""
    t = res.table[(res.table['lineage'] == lineage)].sort_values('score', ascending=False).head(top_n)
    auc = res.auc[t['feature']].copy()
    sign = np.where(t['direction'].to_numpy() > 0, 1.0, -1.0)
    shown = 0.5 + (auc - 0.5) * sign
    order = res.line_lineage.sort_values(key=lambda s: (s != lineage).astype(int)).index
    fig, ax = plt.subplots(figsize=(max(6, 0.3 * top_n + 2), 0.3 * len(order) + 2))
    sns.heatmap(shown.loc[order], cmap='RdBu_r', center=0.5, vmin=0, vmax=1, ax=ax, cbar_kws={'label': 'AUC in marker direction'},
                yticklabels=[f'{s} ({res.line_lineage[s]})' for s in order])
    ax.set_title(f'{lineage}: per-line AUC of top markers')
    fig.tight_layout()
    return _save(fig, save_path)


def plot_class_enrichment(enr: pd.DataFrame, top: int = 12, save_path=None):
    t = enr.head(top).copy()
    t['label'] = t['lineage'] + ' ' + t['kind'] + ' ' + t['lipid_class']
    fig, ax = plt.subplots(figsize=(5, 0.3 * len(t) + 1.5))
    ax.barh(t['label'][::-1], -np.log10(t['p'])[::-1], color='#4c72b0')
    ax.set_xlabel('-log10 p (hypergeometric)')
    fig.tight_layout()
    return _save(fig, save_path)


# ----------------------------------------------------------------------------- classification / transfer
def plot_confusion(cm: pd.DataFrame, title: str = '', save_path=None):
    fig, ax = plt.subplots(figsize=(3.8, 3.2))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)
    ax.set_xlabel('predicted')
    ax.set_ylabel('true')
    ax.set_title(title)
    fig.tight_layout()
    return _save(fig, save_path)


def plot_cv_lines(line_table: pd.DataFrame, lineages=LINEAGES, save_path=None):
    t = line_table.sort_values(['true', 'correct'])
    fig, ax = plt.subplots(figsize=(6, 0.28 * len(t) + 1.5))
    left = np.zeros(len(t))
    for L in lineages:
        ax.barh(t.index, t[L], left=left, color=LINEAGE_COLORS[L], label=L)
        left += t[L].to_numpy()
    ax.set_xlabel('mean predicted probability (held-out cell line)')
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f'{i} [{r.true}]{"" if r.correct else " x"}' for i, r in t.iterrows()], fontsize=7)
    ax.legend(frameon=False, fontsize=7, loc='center left', bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    return _save(fig, save_path)


def plot_sample_proba(samples: pd.DataFrame, lineages=LINEAGES, save_path=None, title: str = ''):
    """Predicted lineage probability of every patient / donor, sorted by diagnosis."""
    s = samples.sort_values(['cohort', 'diagnosis_en'])
    fig, ax = plt.subplots(figsize=(3.6 + 0.0 * len(s), 0.2 * len(s) + 2))
    sns.heatmap(s[list(lineages)], cmap='viridis', vmin=0, vmax=1, ax=ax, cbar_kws={'shrink': 0.5},
                yticklabels=[f'{i} | {d}' for i, d in zip(s.index, s['diagnosis_en'])])
    ax.tick_params(axis='y', labelsize=6)
    ax.set_title(title or 'predicted lineage probability')
    fig.tight_layout()
    return _save(fig, save_path)


def plot_ternary(samples: pd.DataFrame, lineages=LINEAGES, color_by='diagnosis_en', save_path=None, title: str = ''):
    """Simplex view of mean (Myeloid, T, B) probabilities - mixed phenotype lies between the vertices."""
    verts = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    p = samples[list(lineages)].to_numpy()
    p = p / p.sum(axis=1, keepdims=True)
    xy = p @ verts
    pal = _palette(samples[color_by])
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.plot(*np.vstack([verts, verts[:1]]).T, color='k', lw=1)
    for i, L in enumerate(lineages):
        ax.annotate(L, verts[i], fontsize=10, fontweight='bold', ha='center', va='top' if i < 2 else 'bottom',
                    xytext=(0, -6 if i < 2 else 6), textcoords='offset points',
                    color=LINEAGE_COLORS.get({'AML':'Myeloid', 'T-ALL':'T', 'B-ALL':'B'}.get(L,L), 'black'))
    for g, c in pal.items():
        m = (samples[color_by] == g).to_numpy()
        ax.scatter(xy[m, 0], xy[m, 1], color=c, s=36, label=g, edgecolor='white', linewidth=0.5)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.legend(frameon=False, fontsize=7, loc='center left', bbox_to_anchor=(1.0, 0.5))
    ax.set_title(title or 'patient position between lineages')
    fig.tight_layout()
    return _save(fig, save_path)


def plot_permutation(null: np.ndarray, observed: float, title: str = '', save_path=None):
    """Permutation null of the balanced accuracy vs the observed value."""
    fig, ax = plt.subplots(figsize=(4.2, 3))
    ax.hist(null, bins=20, color='#bbbbbb')
    ax.axvline(observed, color='#d62728', lw=2, label=f'observed {observed:.2f}')
    ax.set_xlabel('balanced accuracy (labels shuffled)')
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return _save(fig, save_path)


def plot_concordance(cl_res, pt_res, lineages=LINEAGES, save_path=None):
    """Lineage-vs-others difference in cell lines (x) against patients (y), one panel per lineage."""
    ls = [L for L in lineages if L in cl_res.markers and (pt_res.table['lineage'] == L).any()]
    fig, axes = plt.subplots(1, len(ls), figsize=(4.2 * len(ls), 4), squeeze=False)
    for ax, L in zip(axes[0], ls):
        a = cl_res.table[cl_res.table['lineage'] == L].set_index('feature')
        b = pt_res.table[pt_res.table['lineage'] == L].set_index('feature')
        c = a.index.intersection(b.index)
        ax.scatter(a.loc[c, 'delta'], b.loc[c, 'delta'], s=12, c='#aaaaaa')
        mk = [f for k in ('up', 'down') for f in cl_res.markers[L][k] if f in c]
        ax.scatter(a.loc[mk, 'delta'], b.loc[mk, 'delta'], s=18, c=LINEAGE_COLORS[L], label='cell-line markers')
        ax.axhline(0, color='k', lw=0.5)
        ax.axvline(0, color='k', lw=0.5)
        ax.set_xlabel('delta in cell lines')
        ax.set_ylabel('delta in patients')
        ax.set_title(L)
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return _save(fig, save_path)


def plot_signature_box(samples: pd.DataFrame, lineages=LINEAGES, save_path=None):
    cols = [f'sig_{L}' for L in lineages if f'sig_{L}' in samples]
    fig, axes = plt.subplots(1, len(cols), figsize=(4.2 * len(cols), 3.8), squeeze=False)
    order = sorted(samples['diagnosis_en'].dropna().unique())
    for ax, c in zip(axes[0], cols):
        sns.boxplot(data=samples, x='diagnosis_en', y=c, order=order, ax=ax, color='#dddddd', fliersize=0)
        sns.stripplot(data=samples, x='diagnosis_en', y=c, order=order, ax=ax, size=3.5, color='k')
        ax.set_title(c.replace('sig_', '') + ' signature')
        ax.tick_params(axis='x', rotation=60)
        ax.set_xlabel('')
    fig.tight_layout()
    return _save(fig, save_path)


def plot_joint_embedding(coords: pd.DataFrame, obs: pd.DataFrame, color_by='lineage', point_size: float = 3,
                         highlight_cohort: str = 'cell_line', save_path=None, title: str = '',
                         query_color_by: str = 'diagnosis_en'):
    """Left: cell lines coloured by ``color_by`` over grey queries. Right: queries coloured by ``query_color_by``
    over grey cell lines."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x, y = coords.columns[:2]
    o = obs.loc[coords.index]
    ref = (o['cohort'] == highlight_cohort).to_numpy()
    for ax, group, name, col in zip(axes, [ref, ~ref], [highlight_cohort, 'query'], [color_by, query_color_by]):
        ax.scatter(coords.loc[~group, x], coords.loc[~group, y], s=point_size, c='#e0e0e0', linewidths=0, rasterized=True)
        color_by_ = col
        vals = o.loc[group, color_by_].astype(str)
        pal = _palette(vals)
        ax.scatter(coords.loc[group, x], coords.loc[group, y], s=point_size * 1.5, c=[pal[v] for v in vals],
                   linewidths=0, rasterized=True)
        handles = [plt.Line2D([], [], marker='o', ls='', color=c, label=k, markersize=5) for k, c in pal.items()]
        ax.legend(handles=handles, fontsize=7, frameon=False, loc='best')
        ax.set_title(f'{title} {name} by {color_by_}'.strip())
        ax.set_xlabel(x)
        ax.set_ylabel(y)
    fig.tight_layout()
    return _save(fig, save_path)


def plot_mixture(tab: pd.DataFrame, lineages=LINEAGES, save_path=None, title: str = 'lineage composition (learned from pure patients)',
                 groups=None, col_prefix: str = 'est_'):
    """Stacked bars: estimated lineage proportions per sample, grouped by diagnosis. Held-out pure patients are marked with '*'."""
    t = tab.copy()
    if groups is not None:
        t = t[t['diagnosis_en'].isin(groups)]
    order = list(groups) if groups is not None else sorted(t['diagnosis_en'].fillna('unlabeled').unique())
    t['diagnosis_en'] = t['diagnosis_en'].fillna('unlabeled')
    t = t.assign(_o=t['diagnosis_en'].map({d: i for i, d in enumerate(order)})).sort_values(['_o', f'{col_prefix}Myeloid'], ascending=[True, False])
    n = len(t)
    fig, ax = plt.subplots(figsize=(max(8, 0.32 * n + 2), 4.6))
    bottom = np.zeros(n)
    for k in lineages:
        v = t[f'{col_prefix}{k}'].to_numpy()
        ax.bar(np.arange(n), v, bottom=bottom, color=LINEAGE_COLORS[k], label=k, width=0.85)
        bottom += v
    labels = [f"{s}{'*' if h else ''}" for s, h in zip(t.index, t['heldout'])]
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel('estimated proportion')
    start = 0
    for d, g in t.groupby('_o', sort=True):
        m = len(g)
        ax.text(start + m / 2 - 0.5, 1.02, order[int(d)], ha='center', va='bottom', fontsize=8, rotation=0)
        ax.axvline(start + m - 0.5, color='k', lw=0.6)
        start += m
    ax.set_title(title, pad=22)
    ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=False)
    fig.tight_layout()
    return _save(fig, save_path)


def plot_synthetic_validation(syn: pd.DataFrame, lineages=LINEAGES, save_path=None):
    """Known mixing ratio vs the recovered proportion of the second lineage of each synthetic pair."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
    pair_names = [('B', 'Myeloid'), ('B', 'T'), ('Myeloid', 'T')]
    for ax, (x, y) in zip(axes, pair_names):
        s = syn[(syn['lin_a'] == x) & (syn['lin_b'] == y)]
        if len(s) == 0:
            ax.set_visible(False)
            continue
        ax.scatter(s['ratio_b'] + np.random.default_rng(1).normal(0, 0.012, len(s)), s[f'est_{y}'], s=6, alpha=0.35, color=LINEAGE_COLORS[y], label='estimated')
        ax.plot([0, 1], [0, 1], 'k--', lw=0.8)
        ax.set_title(f'{x} + {y}')
        ax.set_xlabel(f'true share of {y}')
    axes[0].set_ylabel('estimated share')
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return _save(fig, save_path)


def plot_mixed_patients(tab: pd.DataFrame, lineages=LINEAGES, save_path=None,
                        groups=('MPAL-T/My', 'MPAL-B/My', 'MPAL-undiff'), min_frac: float = 0.15,
                        title: str = 'mixed-phenotype patients: predicted lineage composition vs clinical label',
                        width: float = 11.5, row_h: float = 0.5, font_scale: float = 1.0):
    """One row per mixed patient.
    Left: predicted proportion of each lineage (stacked bar, learned from pure patients only).
    Right: the actual (clinical) mixture - filled square = lineage named in the diagnosis, hollow = not named - then the
    predicted top-2 lineages and whether the labelled lineages are both inside them (match / miss).
    'undiff' patients have no lineage named in the label, so only the prediction is shown."""
    lin = list(lineages)
    t = tab[tab['diagnosis_en'].isin(list(groups))].copy()
    if t.empty:
        raise ValueError('no mixed patients in the table')
    t['_g'] = t['diagnosis_en'].map({g: i for i, g in enumerate(groups)})
    t = t.sort_values(['_g', f'est_{lin[0]}'], ascending=[True, False])
    # y positions: a gap between diagnosis groups
    ys, y, prev = [], 0.0, None
    for g in t['_g']:
        if prev is not None and g != prev:
            y += 0.8
        ys.append(y)
        y += 1.0
        prev = g
    ys = np.array(ys)
    fig, ax = plt.subplots(figsize=(width, row_h * len(t) + 2.6))
    left = np.zeros(len(t))
    for k in lin:
        v = t[f'est_{k}'].to_numpy()
        ax.barh(ys, v, left=left, height=0.7, color=LINEAGE_COLORS[k], label=f'{k} (predicted)', edgecolor='white', lw=0.6)
        for yy, l0, vv in zip(ys, left, v):
            if vv >= 0.10:
                ax.text(l0 + vv / 2, yy, f'{vv:.0%}', ha='center', va='center', fontsize=7 * font_scale, color='white')
        left += v
    ax.set_yticks(ys)
    ax.set_yticklabels([f'{s}  (n={int(n)})' for s, n in zip(t.index, t['n_cells'])], fontsize=8 * font_scale)
    ax.set_ylim(ys.max() + 0.9, ys.min() - 0.9)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(['0', '25%', '50%', '75%', '100%'], fontsize=8 * font_scale)
    ax.set_xlabel('predicted proportion', fontsize=9 * font_scale)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)

    # right-hand table: actual mixture squares, predicted top-2, verdict
    xs = {k: 1.07 + 0.075 * i for i, k in enumerate(lin)}
    x_top2, x_ok = 1.38, 1.76
    head_y = ys.min() - 0.95
    ax.text(np.mean(list(xs.values())), head_y, 'actual label', ha='center', va='bottom', fontsize=8 * font_scale, fontweight='bold', clip_on=False)
    for k in lin:
        ax.text(xs[k], head_y + 0.5, {'Myeloid': 'My'}.get(k, k), ha='center', va='bottom', fontsize=7 * font_scale, color=LINEAGE_COLORS[k], clip_on=False)
    ax.text(x_top2, head_y, 'predicted top-2', ha='left', va='bottom', fontsize=8 * font_scale, fontweight='bold', clip_on=False)
    ax.text(x_ok, head_y, 'label vs top-2', ha='left', va='bottom', fontsize=8 * font_scale, fontweight='bold', clip_on=False)
    for yy, (s, r) in zip(ys, t.iterrows()):
        named = set(str(r['expected']).split('+')) - {''}
        for k in lin:
            if named:
                ax.scatter([xs[k]], [yy], s=70 * font_scale ** 2, marker='s', clip_on=False, zorder=3,
                           facecolor=LINEAGE_COLORS[k] if k in named else 'white', edgecolor=LINEAGE_COLORS[k], lw=1.2)
        if not named:
            ax.text(np.mean(list(xs.values())), yy, 'not specified', ha='center', va='center', fontsize=7 * font_scale, color='#777777', clip_on=False)
        ax.text(x_top2, yy, str(r['top2']).replace('Myeloid', 'My').replace('+', ' + '), ha='left', va='center', fontsize=8 * font_scale, clip_on=False)
        if named:
            ok = bool(r['expected_in_top2'])
            ax.text(x_ok, yy, 'match' if ok else 'miss', ha='left', va='center', fontsize=8 * font_scale, clip_on=False,
                    color='#1a7f37' if ok else '#c62828', fontweight='bold')
    # group captions
    for g, idx in t.reset_index(drop=True).groupby('_g').groups.items():
        sub = t.iloc[list(idx)]
        n_ok = int(sub['expected_in_top2'].sum()) if sub['expected'].astype(bool).any() else None
        cap = f'{groups[int(g)]}  (n={len(sub)}' + (f', match {n_ok}/{len(sub)})' if n_ok is not None else ')')
        ax.text(-0.02, ys[list(idx)].min() - 0.62, cap, ha='left', va='bottom', fontsize=8 * font_scale, fontweight='bold', transform=ax.transData)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.07 - 0.012 * len(t) / 4), ncol=len(lin), frameon=False, fontsize=8 * font_scale)
    ax.set_title(title, loc='left', fontsize=10 * font_scale, pad=34)
    fig.subplots_adjust(left=0.2, right=0.62)
    return _save(fig, save_path)
