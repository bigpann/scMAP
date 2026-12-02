"""Figures and their source tables for the patient-centred leukemia notebook."""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu
from sklearn.metrics import auc, roc_auc_score, roc_curve

from . import embed, plot
from .clinical import contrasts
from .cohort import PURE, GROUPS


def save_table(frame, folder, name):
    frame.to_csv(folder / (name+'.csv'), encoding='utf-8-sig')


def heatmap(frame, folder, name, title, center=None, mask=None):
    if frame.empty:
        return
    label_margin = min(5, max(len(str(x)) for x in frame.index) * .08)
    fig, ax = plt.subplots(figsize=(max(7,min(20,.52*len(frame.columns)+4+label_margin)),
                                    max(3,min(18,.29*len(frame)+2))))
    sns.heatmap(frame.astype(float), ax=ax, cmap='vlag' if center is not None else 'viridis',
                center=center, yticklabels=True, mask=None if mask is None else mask.astype(bool))
    if mask is not None:
        ax.set_facecolor('#e6e6e6')
    ax.set_title(title)
    ax.tick_params(axis='x', labelrotation=75, labelsize=8)
    fig.tight_layout()
    plot._save(fig, folder/(name+'.png'))


def cohort_qc(manifest, qc, hist, folder):
    save_table(manifest.join(qc), folder, 'manifest_qc')
    frame = manifest.join(qc).sort_values(['diagnosis','donor'])
    summary = frame.groupby(['cohort','diagnosis']).agg(
        files=('donor','size'), units=('donor','nunique'),
        exported=('exported','sum'), valid=('valid','sum'))
    save_table(summary, folder, 'cohort_counts')
    save_table(hist, folder, 'cell_peak_count_distributions')
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True, gridspec_kw={'height_ratios':[1,1.6]})
    x = np.arange(len(frame))
    axes[0].bar(x, frame.valid, color='#377477')
    axes[0].set_ylabel('Valid cell events')
    distributions = [np.repeat(hist.index.to_numpy(), hist[r].to_numpy()) for r in frame.index]
    axes[1].boxplot(distributions, positions=x, showfliers=True, flierprops={'markersize':1})
    axes[1].set_xticks(x, frame.index, rotation=90, fontsize=7)
    axes[1].set_ylabel('Detected peaks per cell')
    axes[1].set_xlabel('Acquisition file (grouped by diagnosis)')
    fig.tight_layout()
    plot._save(fig, folder/'qc.png')
    return summary


def shared_figure(shared, annotation, folder, top_n=14):
    """The common-direction candidates: one row per peak, one column per disease."""
    save_table(shared, folder, 'shared_evidence')
    top = shared.loc[shared.tier.ne('not shared')].sort_values('q_comb').head(top_n)
    if top.empty:
        return
    columns = [c for c in ['effect_AML','effect_T-ALL','effect_B-ALL'] if c in top.columns]
    mat = top.set_index('feature')[columns]
    classes = annotation.lipid_class.reindex(mat.index).fillna('unknown')
    mat.index = [f'{f}  {c}' for f, c in zip(mat.index, classes)]
    heatmap(mat, folder, 'shared_peaks',
            f'Shared direction vs healthy | {int((shared.tier=="primary").sum())} primary, '
            f'{int((shared.tier=="candidate").sum())} candidate | top {len(mat)} by combined q',
            center=0)


def specific_figure(table, annotation, folder, top_n=18):
    """Each disease against the other two: a peak must move the same way in both contrasts."""
    mean = table.loc[table.metric.eq('mean')]
    effect = mean.pivot_table(index='feature', columns=['left','right'], values='effect')
    keys = set(effect.columns)

    def oriented(a, b):
        if (a, b) in keys:
            return effect[(a, b)]
        return -effect[(b, a)]

    rows = {}
    for disease in PURE:
        others = [o for o in PURE if o != disease]
        e1, e2 = oriented(disease, others[0]), oriented(disease, others[1])
        same = np.sign(e1).eq(np.sign(e2))
        rows[disease] = pd.Series(np.where(same, np.minimum(e1.abs(), e2.abs())*np.sign(e1), 0.0),
                                  index=effect.index)
    spec = pd.DataFrame(rows)
    spec = spec.loc[spec.abs().max(axis=1).sort_values(ascending=False).head(top_n).index]
    classes = annotation.lipid_class.reindex(spec.index).fillna('unknown')
    spec.index = [f'{f}  {c}' for f, c in zip(spec.index, classes)]
    save_table(spec, folder, 'specific_peaks')
    heatmap(spec, folder, 'specific_peaks',
            'Disease-specific peaks: min |effect| across the two remaining diseases', center=0)


def class_share_figure(shares, table, donors, folder, top_n=9):
    save_table(shares, folder, 'class_shares')
    save_table(table, folder, 'class_contrasts')
    if shares.empty:
        return
    ann = donors.loc[shares.index, ['group']]
    groups = [g for g in ('AML','T-ALL','B-ALL','MPAL','Healthy') if ann.group.eq(g).any()]
    classes = shares.mean().sort_values(ascending=False).head(top_n).index
    long = (shares[classes].melt(ignore_index=False, var_name='lipid_class', value_name='share')
            .join(ann.group))
    fig, ax = plt.subplots(figsize=(max(9, .95*len(classes)+2.5), 4.8))
    sns.boxplot(data=long, x='lipid_class', y='share', hue='group', hue_order=groups, ax=ax,
                showfliers=False, linewidth=.8, saturation=.55)
    sns.stripplot(data=long, x='lipid_class', y='share', hue='group', hue_order=groups, ax=ax,
                  dodge=True, size=2.6, alpha=.85, legend=False)
    ax.set(xlabel='Lipid class (single assignment only)', ylabel='Share of annotated lipid signal')
    ax.legend(fontsize=7, ncol=len(groups), loc='upper center', bbox_to_anchor=(.5, 1.16), frameon=False)
    ax.tick_params(axis='x', labelrotation=25)
    fig.tight_layout()
    plot._save(fig, folder/'class_share.png')


def joint_figure(space, folder):
    """Every cell in one PCA and one UMAP, then the neighbourhoods and the clusters."""
    coords = space['coords']
    pca = space['pca'].reindex(coords.index)
    groups = space['groups'].reindex(coords.index)
    share = space['patient_share']
    save_table(share, folder, 'mpal_neighbour_share')
    save_table(space['composition'], folder, 'cluster_composition')
    palette = {'AML': '#377477', 'T-ALL': '#e07a3f', 'B-ALL': '#7b6bb0', 'MPAL': '#c0392b'}

    fig = plt.figure(figsize=(16, 12))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 1])
    for k, (frame, xlab, ylab, title) in enumerate((
            (pca, 'PC1', 'PC2', f'PCA of all cells (n={len(pca)}, PC1+PC2 {space["explained"]:.0%})'),
            (coords, 'UMAP1', 'UMAP2', f'UMAP of all cells (n={len(coords)})'))):
        ax = fig.add_subplot(grid[0, k])
        for g in ('AML', 'T-ALL', 'B-ALL', 'MPAL'):
            mask = groups.eq(g)
            ax.scatter(frame.loc[mask, xlab], frame.loc[mask, ylab],
                       s=3 if g == 'MPAL' else 2, alpha=.75 if g == 'MPAL' else .35,
                       color=palette[g], label=f'{g} ({int(mask.sum()):,})', linewidths=0, rasterized=True)
        ax.set(title=title, xlabel=xlab, ylabel=ylab)
        ax.legend(markerscale=6, fontsize=9, frameon=False, loc='upper right')
    ax = fig.add_subplot(grid[1, 0])
    order = share.sort_values(list(PURE), ascending=False)
    left = np.zeros(len(order))
    for g, colour in zip(PURE, ['#377477', '#e07a3f', '#7b6bb0']):
        ax.barh(np.arange(len(order)), order[g].to_numpy(), left=left, color=colour, label=g, height=.75)
        left += order[g].to_numpy()
    ax.set_yticks(np.arange(len(order)), [f'{d}  {m}' for d, m in zip(order.index, order['mode'])], fontsize=8)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel='share of nearest pure neighbours', ylabel='patient  mode')
    ax.legend(fontsize=7, ncol=3, frameon=False, loc='lower right')
    ax.set_title('Which disease does each mixed cell sit next to?', fontsize=9)

    ax = fig.add_subplot(grid[1, 1])
    comp = space['composition']
    left = np.zeros(len(comp))
    for g, colour in zip(PURE, ['#377477', '#e07a3f', '#7b6bb0']):
        if g in comp:
            ax.barh(np.arange(len(comp)), comp[g].to_numpy(), left=left, color=colour, label=g, height=.75)
            left += comp[g].to_numpy()
    ax.set_yticks(np.arange(len(comp)), [f'cluster {c}' for c in comp.index], fontsize=8)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel='share of cells in the cluster', ylabel='')
    ax.set_title('Unsupervised clusters and their group makeup', fontsize=9)
    fig.tight_layout()
    plot._save(fig, folder/'joint_space.png')


def model_comparison_figure(table, chosen, folder):
    """Same pipeline, different learners: patient accuracy against mixed-patient AUC."""
    save_table(table, folder, 'model_comparison')
    fig, ax = plt.subplots(figsize=(9.5, 6))
    # learners that share an AUC would otherwise stack their labels in the same place:
    # within a band, alternate above/below and shift right-hand labels further up
    order = table.sort_values(['mpal_auc', 'patient'], ascending=[False, True])
    offset, align, seen = {}, {}, {}
    for _, row in order.iterrows():
        key = round(row.mpal_auc, 6)
        i = seen.get(key, 0)
        offset[row.model] = [14, -16, 26, -28][i % 4]
        align[row.model] = 'right' if i % 2 else 'left'
        seen[key] = i + 1
    for _, row in table.iterrows():
        is_chosen = row.model == chosen
        ax.scatter(row.patient, row.mpal_auc, s=150 if is_chosen else 70,
                   color='#c0392b' if is_chosen else '#457d83',
                   edgecolor='black' if is_chosen else 'none', zorder=3 if is_chosen else 2)
        shift = 6 if align[row.model] == 'left' else -6
        ax.annotate(row.model, (row.patient, row.mpal_auc), fontsize=7.5,
                    xytext=(shift, offset[row.model]), textcoords='offset points',
                    ha=align[row.model])
    ax.axhline(.5, color='0.7', ls=':', lw=1)
    ax.axvline(1/3, color='0.7', ls=':', lw=1)
    ax.set(xlabel='patient-level accuracy (33 pure patients)',
           ylabel='MPAL AUC (T/M vs B/M, 17 patients)',
           xlim=(.25, .75), ylim=(.35, .9),
           title=f'Same pipeline, different learners | chosen: {chosen}')
    fig.tight_layout()
    plot._save(fig, folder/'model_comparison.png')


def final_figure(result, summary, p_t, clinical_label, folder):
    """Confusion, per-lineage recall and the mixed-patient ROC in one place."""
    save_table(result, folder, 'validation_patients')
    save_table(summary, folder, 'validation_summary')
    save_table(pd.DataFrame({'p_T': p_t, 'clinical': clinical_label.reindex(p_t.index)}),
               folder, 'mpal_scores')
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={'width_ratios': [1, 1.05, 1]})
    table = pd.crosstab(result['truth'], result['prediction']).reindex(index=PURE, columns=PURE, fill_value=0)
    sns.heatmap(table, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[0])
    axes[0].set(title='Pure patients, held out', xlabel='predicted', ylabel='truth')

    ax = axes[1]
    row = summary.iloc[0]
    values = [row[f'recall_{g}'] for g in PURE] + [row.accuracy]
    bars = ax.bar(range(len(values)), values, color=['#377477','#e07a3f','#7b6bb0','#a84f35'])
    ax.bar_label(bars, labels=[f'{v:.0%}' for v in values], padding=3)
    ax.set_xticks(range(len(values)), list(PURE)+['overall'])
    ax.set(ylim=(0, 1.08), ylabel='recall / accuracy')
    ax.set_title(f'accuracy {row.accuracy:.0%}  (95% CI {row.ci_low:.0%}–{row.ci_high:.0%})')

    ax = axes[2]
    truth = clinical_label.reindex(p_t.index).eq('T/M').astype(int)
    fpr, tpr, _ = roc_curve(truth, p_t)
    ax.step(fpr, tpr, where='post', color='#27686b')
    ax.plot([0, 1], [0, 1], ls=':', lw=1, color='grey')
    ax.set(xlim=(-.02, 1.02), ylim=(-.02, 1.02), xlabel='false positive rate', ylabel='true positive rate')
    ax.set_title(f'MPAL T/M vs B/M   AUC {roc_auc_score(truth, p_t):.3f}\n'
                 f'balanced accuracy {row.mpal_balanced_accuracy:.2f}')
    fig.tight_layout()
    plot._save(fig, folder/'final_model.png')


def marker_figure(table, mean, label, folder):
    """One column per class: the peaks that put that class above or below the rest."""
    save_table(table, folder, 'class_markers')
    groups = list(dict.fromkeys(table.group))
    colors = {'AML': '#2f6d7a', 'T-ALL': '#d9822b', 'B-ALL': '#7b5ea7'}
    fig, axes = plt.subplots(1, len(groups), figsize=(2.7 * len(groups), 6.0))
    for ax, group in zip(np.atleast_1d(axes), groups):
        sub = table[table.group.eq(group)]
        values = mean.loc[label.index]
        for i, row in enumerate(sub.itertuples()):
            x = value = np.log10(values[row.feature].to_numpy() + 1e-4)
            inside = label.eq(group).to_numpy()
            rng = np.random.default_rng(i)
            ax.scatter(x[~inside], np.full((~inside).sum(), i) + rng.normal(0, .06, (~inside).sum()),
                       s=18, color='0.72', edgecolor='none', zorder=2)
            ax.scatter(x[inside], np.full(inside.sum(), i) + rng.normal(0, .06, inside.sum()),
                       s=26, color=colors.get(group, '#333'), edgecolor='white', linewidth=.3, zorder=3)
            edge = np.log10(row.median_other + 1e-4)
            ax.plot([edge, edge], [i - .3, i + .3], color='0.4', lw=1, ls='--', zorder=1)
            ax.text(1.01, i, f'AUC {row.auc:.2f}', transform=ax.get_yaxis_transform(),
                    fontsize=8.5, va='center', color='0.25')
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels([f'{r.feature} {r.direction}' for r in sub.itertuples()], fontsize=8.5)
        ax.set_ylim(-.6, len(sub) - .4)
        ax.invert_yaxis()
        ax.set_xlabel('log10 relative signal', fontsize=9)
        ax.set_title(f'{group} vs rest (n={int(label.eq(group).sum())})', fontsize=11)
        ax.tick_params(axis='x', labelsize=7)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    fig.suptitle('Patient-level markers: coloured dots are the class, grey are everyone else',
                 fontsize=10, y=.985)
    fig.tight_layout(rect=(0, 0, 1, .95))
    plot._save(fig, folder / 'class_markers.png')


def model_importance_figure(coef, importance, ablation, annotation, folder, top_n=12):
    """Which peaks carry the classifier, and how fast it collapses without them."""
    save_table(coef, folder, 'model_coef')
    save_table(importance, folder, 'model_importance')
    save_table(ablation, folder, 'model_ablation')
    keep = list(coef.abs().max(axis=1).sort_values(ascending=False).head(top_n).index)
    classes = annotation.lipid_class.reindex(keep).fillna('unknown')
    weights = coef.loc[keep, list(PURE)].fillna(0.0)

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 0.42*len(keep)+2.4),
                             gridspec_kw={'width_ratios': [1.1, 1]})
    ax = axes[0]
    limit = np.abs(weights.to_numpy()).max()
    sns.heatmap(pd.DataFrame(weights.to_numpy(), index=[f'{f}  {c}' for f, c in zip(keep, classes)],
                             columns=weights.columns),
                annot=True, fmt='+.2f', cmap='vlag', center=0, vmin=-limit, vmax=limit,
                cbar_kws={'label': 'weight of 1 SD'}, ax=ax)
    ax.set(title='Classifier weight per peak', xlabel='class', ylabel='peak')
    ax.tick_params(axis='y', labelsize=8)

    ax = axes[1]
    ax.fill_between(ablation.index, ablation['min'], ablation['max'], color='#377477', alpha=.18,
                    lw=0, label='fold range')
    ax.plot(ablation.index, ablation['mean'], color='#27686b', lw=2.2, marker='o', ms=4,
            label='accuracy when shuffled')
    ax.axhline(1/len(PURE), color='0.45', ls='--', lw=1)
    ax.annotate('chance (1/3)', (ablation.index[-1], 1/3), xytext=(-4, 6),
                textcoords='offset points', ha='right', fontsize=8, color='0.35')
    ax.set(xlabel='strongest k peaks shuffled together', ylabel='patient-level accuracy',
           ylim=(0, .8))
    peak = ax.annotate(f'k = 1 : {ablation["mean"].iloc[0]:.0%}', (1, ablation['mean'].iloc[0]),
                       xytext=(8, 8), textcoords='offset points', fontsize=8)
    tail = ax.annotate(f'k = {int(ablation.index[-1])} : {ablation["mean"].iloc[-1]:.0%}',
                       (ablation.index[-1], ablation['mean'].iloc[-1]), xytext=(-8, 10),
                       textcoords='offset points', ha='right', fontsize=8)

    share = (coef.abs().max(axis=1).sort_values(ascending=False).cumsum()
             / coef.abs().max(axis=1).sum())
    twin = ax.twinx()
    line, = twin.plot(np.arange(1, len(share)+1), share.to_numpy(), color='#e07a3f', lw=1.8, ls='-.')
    twin.set(ylabel='cumulative share of total weight', ylim=(0, 1.02))
    twin.tick_params(axis='y', labelsize=8, colors='#e07a3f')
    ax.set_xlim(0, 80)
    ax.set_xticks([1, 5, 10, 20, 30, 40, 55, 77])
    line.set_label('cumulative weight share')
    h1, l1 = ax.get_legend_handles_labels()
    ax.legend(h1+[line], l1+['cumulative weight share'], frameon=False, fontsize=8,
              loc='upper right')
    ax.set_title('Half the weight sits in 20 of 77 peaks; shuffling the strongest 5 costs 20 points')
    fig.tight_layout()
    plot._save(fig, folder/'model_importance.png')
