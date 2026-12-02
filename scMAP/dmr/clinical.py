"""Patient contrasts, shared-direction testing, and the pure-to-mixed transfer."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from . import diff
from .cohort import PURE


def learners():
    """Every learner compared by the project, with one shared set of settings each.

    Both the final transfer and the model comparison read this table, so a learner can never
    be tuned in one place and scored with different settings in the other.
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                                  RandomForestClassifier)
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    return {
        'logistic': lambda: LogisticRegression(C=0.1, class_weight='balanced', max_iter=400),
        'LDA': lambda: LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'),
        'kNN': lambda: KNeighborsClassifier(n_neighbors=15, weights='distance'),
        'SVM rbf': lambda: SVC(C=2, kernel='rbf', class_weight='balanced', probability=True),
        'random forest': lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                        class_weight='balanced', n_jobs=4, random_state=0),
        'extra trees': lambda: ExtraTreesClassifier(n_estimators=300, min_samples_leaf=5,
                                                    class_weight='balanced', n_jobs=4, random_state=0),
        'gradient boosting': lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=.1,
                                                                    max_leaf_nodes=15, random_state=0),
        'MLP': lambda: MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=300, random_state=0),
    }


def contrasts(profiles, labels, pairs, *, seed=0, n_boot=2000):
    """Mann-Whitney intervals and tests for contrasts of donor means.

    A rank test is used because a group can hold four donors, the intensities are skewed,
    and some of the same machinery is reused on bounded state fractions. The interval is a
    percentile bootstrap of the mean difference; control BH FDR per metric and contrast.
    """
    tables = []
    for metric, matrix in profiles.items():
        for left, right in pairs:
            a = matrix.loc[labels.index[labels.eq(left)]]
            b = matrix.loc[labels.index[labels.eq(right)]]
            if min(len(a), len(b)) < 2:
                continue
            delta = a.mean() - b.mean()
            p = _mann_whitney(a, b)
            q = pd.Series(np.nan, index=p.index)
            tested = p.dropna()
            if len(tested):
                q.loc[tested.index] = diff.bh_fdr(tested.to_numpy())
            lo, hi = _bootstrap_interval(a, b, seed=seed, n_boot=n_boot)
            stable = pd.Series(pd.NA, index=p.index, dtype='boolean')
            if right == 'Healthy':
                leave_one = pd.concat([a.mean()-b.drop(donor).mean() for donor in b.index], axis=1)
                stable = leave_one.mul(delta, axis=0).gt(0).all(axis=1)
            table = pd.DataFrame(dict(effect=delta, lo=lo, hi=hi, p=p, q=q,
                                      n_left=len(a), n_right=len(b), donor_stable=stable))
            tables.append(table.rename_axis('feature').reset_index().assign(metric=metric,left=left,right=right))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def _mann_whitney(a, b):
    """Two-sided Mann-Whitney U per feature; p=1 when both groups are a single constant."""
    out = np.ones(a.shape[1])
    av, bv = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    for j in range(a.shape[1]):
        x, y = av[:,j], bv[:,j]
        x, y = x[np.isfinite(x)], y[np.isfinite(y)]
        if x.size == 0 or y.size == 0:
            out[j] = np.nan
            continue
        if np.all(x == x[0]) and np.all(y == y[0]) and x[0] == y[0]:
            continue
        out[j] = stats.mannwhitneyu(x, y, alternative='two-sided').pvalue
    return pd.Series(out, index=a.columns)


def _bootstrap_interval(a, b, *, seed=0, n_boot=2000):
    """Percentile interval for the difference of group means, resampling donors."""
    rng = np.random.default_rng(seed)
    av, bv = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    ra = rng.integers(0, len(av), (n_boot, len(av)))
    rb = rng.integers(0, len(bv), (n_boot, len(bv)))
    boot = np.nanmean(av[ra], axis=1) - np.nanmean(bv[rb], axis=1)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return (pd.Series(lo, index=a.columns), pd.Series(hi, index=a.columns))


def disease_contrasts(profiles, donors):
    group = donors.loc[donors.cohort.eq('clinical'), 'group']
    pairs = [(g,'Healthy') for g in PURE] + list(combinations(PURE, 2)) + [('MPAL',g) for g in PURE]
    return contrasts(profiles, group, pairs)


def shared_evidence(table, *, healthy='Healthy', lineages=PURE,
                    q_primary=.05, q_candidate=.10, min_effect=.3):
    """Do the three diseases move the same way against healthy? Stouffer combination.

    Each disease contributes a signed z from its one-sided p in the observed direction; the
    combination is stronger than demanding that every disease pass FDR on its own, which is an
    intersection of three tests and therefore nearly always empty at this sample size.
    """
    data = table.loc[table.metric.eq('mean') & table.right.eq(healthy)]
    if data.empty:
        return pd.DataFrame()
    effect = data.pivot(index='feature', columns='left', values='effect').reindex(columns=list(lineages))
    p = data.pivot(index='feature', columns='left', values='p').reindex(columns=list(lineages))
    q = data.pivot(index='feature', columns='left', values='q').reindex(columns=list(lineages))
    signs = np.sign(effect.to_numpy())
    one_sided = np.where(signs >= 0, p.to_numpy()/2, 1-p.to_numpy()/2)
    z = stats.norm.isf(np.clip(one_sided, 1e-300, 1-1e-12))*signs
    combined = np.nanmean(z, axis=1)*np.sqrt(len(lineages))
    result = pd.DataFrame({
        'Z': combined,
        'p_comb': 2*stats.norm.sf(np.abs(combined)),
        'direction': np.select([np.all(signs > 0, axis=1), np.all(signs < 0, axis=1)],
                               ['up', 'down'], default='mixed'),
        'min_abs_effect': effect.abs().min(axis=1),
        'max_q_individual': q.max(axis=1),
    }, index=effect.index)
    result = result.join(effect.add_prefix('effect_')).join(q.add_prefix('q_'))
    result['q_comb'] = diff.bh_fdr(result.p_comb.fillna(1).to_numpy())
    same = result.direction.ne('mixed') & result.min_abs_effect.ge(min_effect)
    result['tier'] = np.select(
        [same & result.q_comb.lt(q_primary), same & result.q_comb.lt(q_candidate)],
        ['primary', 'candidate'], default='not shared')
    return result.rename_axis('feature').reset_index()


def class_profiles(raw_mean, annotation, *, min_peaks=1):
    """Share of the annotated lipid signal held by each single-class assignment.

    Peaks whose reference table gives two candidate classes, or none, stay out of the
    per-class sums but are reported in the accompanying count table.
    """
    classes = annotation.lipid_class.reindex(raw_mean.columns)
    keep = classes.notna() & ~classes.astype(str).str.contains('unknown|/', regex=True)
    if not keep.any():
        return pd.DataFrame(index=raw_mean.index), pd.Series(dtype=int)
    counts = classes[keep].value_counts()
    counts = counts[counts >= min_peaks]
    mat = raw_mean.loc[:, keep].T.groupby(classes[keep]).sum().T
    mat = mat.reindex(columns=counts.index).fillna(0.0)
    return mat.div(mat.sum(axis=1).replace(0, np.nan), axis=0), counts


def _auc(pos, neg):
    """Rank-based separation of two groups, equivalent to the Mann-Whitney U."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order), float)
    ranks[order] = np.arange(1, len(order) + 1)
    head = ranks[:len(pos)].sum()
    return (head - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def class_markers(mean, label, *, classes=('AML', 'T-ALL', 'B-ALL'), top=8,
                  direction='up', n_boot=300, seed=0):
    """Marker tables for one-vs-rest class discrimination at the patient level.

    A marker here is a peak that puts the patients of a class above (or below)
    everyone else.  The reported AUC is the share of class/other patient pairs
    ordered correctly, so 0.5 is a coin flip and 1.0 is a clean split; the
    interval comes from resampling patients, and ``consistency`` is the fraction
    of that class's patients on the expected side of the others' median.

    ``direction='up'`` keeps only peaks that are higher in the class (the usual
    marker definition), ``'down'`` only lower ones, ``'both'`` ranks either side.
    """
    rng = np.random.default_rng(seed)
    label = label.loc[label.index.intersection(mean.index)]
    mean = mean.loc[label.index]
    rows = []
    for group in classes:
        inside = label.eq(group).to_numpy()
        outside = ~inside
        for feature in mean.columns:
            values = mean[feature].to_numpy(float)
            a = _auc(values[inside], values[outside])
            if direction != 'both' and ((a >= 0.5) != (direction == 'up')):
                continue
            boots = []
            for _ in range(n_boot):
                pick = rng.integers(0, len(values), len(values))
                hit = inside[pick]
                b = _auc(values[pick][hit], values[pick][~hit])
                if not np.isnan(b):
                    boots.append(b)
            up = a >= 0.5
            if not up:                       # a marker low in the class is as strong as one high in it
                a = 1 - a
                boots = [1 - b for b in boots]
            lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
            edge = np.median(values[outside])
            share = float(np.mean(values[inside] > edge) if up else np.mean(values[inside] < edge))
            rows.append(dict(
                group=group, feature=feature, auc=a, auc_lo=lo, auc_hi=hi,
                direction='up' if up else 'down', consistency=share,
                median_class=float(np.median(values[inside])),
                median_other=float(np.median(values[outside])),
            ))
    table = pd.DataFrame(rows)
    table['fold'] = table.median_class / table.median_other.replace(0, np.nan)
    table = table.sort_values(['group', 'auc'], ascending=[True, False])
    return table.groupby('group', group_keys=False).head(top).reset_index(drop=True)


def patient_cells(cells, manifest, donors, *, cap=300, seed=1):
    """One row per cell for the given patients; at most ``cap`` cells kept per patient."""
    rng = np.random.default_rng(seed)
    blocks, meta = [], []
    for donor in donors:
        runs = manifest.index[manifest.donor.eq(donor) & manifest.group.ne('AML-R')]
        mats = [cells[r] for r in runs if r in cells]
        if not mats:
            continue
        matrix = pd.concat(mats)
        if cap is not None and len(matrix) > cap:
            matrix = matrix.iloc[rng.choice(len(matrix), cap, replace=False)]
        blocks.append(matrix)
        meta.append(pd.Series(donor, index=matrix.index))
    return pd.concat(blocks), pd.concat(meta)


def cell_matrix(cells, manifest, label, *, cap=300, seed=1):
    """Cell matrix whose every row carries its patient's label."""
    return patient_cells(cells, manifest, list(label.index), cap=cap, seed=seed)


def model_importance(cells, manifest, pure_label, *, peak_min=0.2, cap=300, seed=1,
                     n_splits=5, model='logistic',
                     ablation_steps=(1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 40, 55, 77),
                     shuffle_repeats=5):
    """Which peaks carry the classifier: standardised weights plus two shuffle tests.

    ``coef`` holds the weight of one standard deviation of each peak for each class from a fit on
    all patients, which is what a reader can compare across peaks. ``importance`` holds the drop
    in patient-level accuracy when a single peak is shuffled in the held-out fold. ``ablation``
    repeats that for the k strongest peaks shuffled together, which shows how few peaks the model
    actually stands on.
    """
    clf = learners()[model]()
    X, meta = cell_matrix(cells, manifest, pure_label, cap=cap, seed=seed)
    detected = (X > 0).mean()
    panel = list(detected[detected >= peak_min].index)
    panel = [f for f in panel if X[f].std() > 0] or list(X.columns)
    A = X[panel]
    g = meta.to_numpy()
    y = pure_label.loc[g].to_numpy()

    full = StandardScaler().fit(A)
    fitted = clf.fit(full.transform(A), y)
    coef = pd.DataFrame(fitted.coef_, index=fitted.classes_, columns=panel).T
    order = list(coef.abs().max(axis=1).sort_values(ascending=False).index)

    rows, curve = [], []
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=0).split(pure_label.index, pure_label)
    for fold, (trp, tep) in enumerate(folds):
        tr = np.isin(g, pure_label.index[trp])
        te = np.isin(g, pure_label.index[tep])
        scaler = StandardScaler().fit(A[tr])
        held_model = learners()[model]().fit(scaler.transform(A[tr]), y[tr])
        held = meta[te].to_numpy()
        truth = pure_label.loc[sorted(set(held))]

        def hits(values):
            prob = pd.DataFrame(held_model.predict_proba(scaler.transform(values)),
                                index=held, columns=held_model.classes_)
            return prob.groupby(level=0).mean().idxmax(axis=1).eq(truth).mean()

        base = hits(A[te])
        for repeat in range(shuffle_repeats):
            rng = np.random.default_rng(1000*fold + repeat)
            for feature in panel:
                shuffled = A[te].copy()
                shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())
                rows.append(dict(feature=feature, fold=fold, drop=base - hits(shuffled)))
            for k in ablation_steps:
                shuffled = A[te].copy()
                for feature in order[:k]:
                    shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())
                curve.append(dict(k=int(k), fold=fold, repeat=repeat, accuracy=hits(shuffled)))
    importance = (pd.DataFrame(rows).groupby('feature')['drop']
                  .agg(['mean', 'min', 'max']).reindex(panel))
    ablation = pd.DataFrame(curve).groupby('k')['accuracy'].agg(['mean', 'min', 'max'])
    return coef, importance, ablation


def lineage_transfer(cells, manifest, pure_label, queries, *, peak_min=0.2, k=15,
                     cap=300, seed=1, n_splits=5, model='logistic'):
    """Fit one classifier on pure-patient cells and apply it unchanged to the mixed patients.

    Peaks are kept when detected in at least ``peak_min`` of the pure cells. Every cell of a
    held-out patient is predicted, the probabilities are averaged within that patient, and the
    mixed patients are scored by the same averaged probabilities.

    The default learner is chosen by the metrics that survive class imbalance: on this cohort
    logistic regression beats kNN on both MPAL AUC and patient-level balanced accuracy, while
    kNN only leads on raw accuracy, which the 13 : 4 split of the mixed patients inflates.
    """
    clf = learners()[model]()
    X, meta = cell_matrix(cells, manifest, pure_label, cap=cap, seed=seed)
    detected = (X > 0).mean()
    panel = list(detected[detected >= peak_min].index)
    panel = [f for f in panel if X[f].std() > 0] or list(X.columns)
    A = X[panel]
    g = meta.to_numpy()
    y = pure_label.loc[g].to_numpy()

    Xq, mq = patient_cells(cells, manifest, list(queries), cap=cap, seed=seed)
    Q = Xq[panel]

    folds = StratifiedKFold(n_splits, shuffle=True, random_state=0).split(pure_label.index, pure_label)
    truth, prediction, probability = [], [], {}
    query_score = pd.DataFrame(index=list(queries), columns=['p_T'], dtype=float)
    for trp, tep in folds:
        tr = np.isin(g, pure_label.index[trp])
        te = np.isin(g, pure_label.index[tep])
        scaler = StandardScaler().fit(A[tr])
        fitted = clf.fit(scaler.transform(A[tr]), y[tr])
        held = meta[te].to_numpy()
        pr = pd.DataFrame(fitted.predict_proba(scaler.transform(A[te])), index=held,
                          columns=fitted.classes_)
        for donor, row in pr.groupby(level=0).mean().iterrows():
            truth.append(pure_label[donor])
            prediction.append(row.idxmax())
            probability[donor] = row
        pq = pd.DataFrame(fitted.predict_proba(scaler.transform(Q)), index=mq.to_numpy(),
                          columns=fitted.classes_)
        for donor, row in pq.groupby(level=0).mean().iterrows():
            total = row.get('T-ALL', 0.0) + row.get('B-ALL', 0.0)
            query_score.loc[donor, 'p_T'] = row.get('T-ALL', 0.0)/total if total > 0 else np.nan
    result = pd.DataFrame({'truth': truth, 'prediction': prediction}).set_index(
        pd.Index([d for d in probability], name='donor'))
    return result, pd.DataFrame(probability).T, query_score['p_T'].astype(float), len(panel)


def lineage_transfer_summary(result, p_t, clinical):
    """Patient accuracy for the pure set and AUC / balanced accuracy for the mixed set."""
    hit = result['prediction'].eq(result['truth'])
    ci = stats.binomtest(int(hit.sum()), len(hit)).proportion_ci()
    recall = hit.groupby(result['truth']).mean()
    valid = p_t.dropna()
    truth = clinical.reindex(valid.index).eq('T/M')
    call = valid.ge(0.5)
    sensitivity = float(call[truth].mean())
    specificity = float((~call[~truth]).mean())
    auc = roc_auc_score(truth.astype(int), valid) if truth.nunique() == 2 else np.nan
    return pd.DataFrame([dict(
        correct=int(hit.sum()), patients=len(hit), accuracy=float(hit.mean()),
        ci_low=ci.low, ci_high=ci.high,
        **{f'recall_{g}': float(recall.get(g, np.nan)) for g in PURE},
        mpal_patients=len(valid), mpal_auc=float(auc),
        mpal_sensitivity=sensitivity, mpal_specificity=specificity,
        mpal_balanced_accuracy=(sensitivity+specificity)/2)])


def joint_space(cells, manifest, labels, *, peak_min=0.2, cap=None, display_cap=None,
                n_components=20, n_clusters=8, k=25, seed=0):
    """One embedding for the three pure diseases and the mixed patients, plus neighbourhoods.

    Every cell is kept: no subsampling at any step. Neighbours are always searched among pure
    cells only, so a mixed cell is described by the disease it sits next to rather than by the
    other cells of the same patient.
    """
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors
    from . import embed
    X, meta = patient_cells(cells, manifest, list(labels.index), cap=cap, seed=seed)
    detected = (X > 0).mean()
    panel = [f for f in detected[detected >= peak_min].index if X[f].std() > 0] or list(X.columns)
    A = X[panel]
    Z = (A - A.mean()) / A.std().replace(0, 1)
    pca = PCA(n_components=min(n_components, Z.shape[1], len(Z)-1), random_state=seed)
    scores = pca.fit_transform(Z.to_numpy())
    pcs = pd.DataFrame(scores, index=X.index, columns=[f'PC{i+1}' for i in range(scores.shape[1])])
    groups = labels.loc[meta.to_numpy()].to_numpy()
    pure = groups != 'MPAL'

    index = NearestNeighbors(n_neighbors=k).fit(pcs[pure].to_numpy())
    _, hit = index.kneighbors(pcs[~pure].to_numpy())
    neighbour_groups = groups[pure][hit]
    share = pd.DataFrame({
        g: (neighbour_groups == g).mean(axis=1) for g in PURE
    }, index=meta[~pure].to_numpy())
    per_patient = share.groupby(level=0).mean()
    per_patient['dominant'] = per_patient.idxmax(axis=1)
    top2 = per_patient[list(PURE)].apply(lambda r: r.nlargest(2), axis=1)
    per_patient['mode'] = np.where(
        top2.iloc[:, 0] >= .6, 'A one-disease',
        np.where(top2.iloc[:, 1] >= .25, 'B mixed', 'C diffuse'))

    span = min(10, pcs.shape[1])
    coords = embed.run_umap(pcs.iloc[:, :span], n_neighbors=15, seed=seed)
    clusters = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(pcs.to_numpy())
    composition = pd.crosstab(pd.Series(clusters, name='cluster'), pd.Series(groups, name='group'),
                              normalize='index')
    cell_donor = pd.Series(meta.to_numpy(), index=meta.index).reindex(coords.index)
    on_map = cell_donor.isin(per_patient.index)
    centroids = coords[on_map.to_numpy()].groupby(cell_donor[on_map].to_numpy()).mean()
    return dict(coords=coords, pca=pcs.iloc[:, :2], groups=pd.Series(groups, index=meta.index),
                clusters=pd.Series(clusters, index=meta.index), composition=composition,
                patient_share=per_patient, patient_centroids=centroids,
                panel_size=len(panel), explained=float(pca.explained_variance_ratio_[:2].sum()))


def model_sweep(cells, manifest, pure_label, queries, clinical_label, *, peak_min=0.2,
                cap=300, seed=1, models=None):
    """Every learner on the same panel, folds and aggregation rule."""
    models = models or learners()
    X, meta = cell_matrix(cells, manifest, pure_label, cap=cap, seed=seed)
    detected = (X > 0).mean()
    panel = [f for f in detected[detected >= peak_min].index if X[f].std() > 0] or list(X.columns)
    A = X[panel]
    Xq, mq = patient_cells(cells, manifest, list(queries), cap=cap, seed=seed)
    Q = Xq[panel]
    g = meta.to_numpy()
    y = pure_label.loc[g].to_numpy()
    rows = []
    for name, make in models.items():
        cell_hit, pat_hit = [], []
        q_score = pd.DataFrame(index=list(queries), columns=['p_T'], dtype=float)
        for trp, tep in StratifiedKFold(5, shuffle=True, random_state=0).split(pure_label.index, pure_label):
            tr = np.isin(g, pure_label.index[trp]); te = np.isin(g, pure_label.index[tep])
            scaler = StandardScaler().fit(A[tr])
            clf = make().fit(scaler.transform(A[tr]), y[tr])
            cell_hit.append(float((clf.predict(scaler.transform(A[te])) == y[te]).mean()))
            pr = pd.DataFrame(clf.predict_proba(scaler.transform(A[te])), index=g[te], columns=clf.classes_)
            pat_hit.append(float(pr.groupby(level=0).mean().idxmax(axis=1).eq(
                pure_label.reindex(pr.groupby(level=0).mean().index)).mean()))
            pq = pd.DataFrame(clf.predict_proba(scaler.transform(Q)), index=mq.to_numpy(), columns=clf.classes_)
            for donor, row in pq.groupby(level=0).mean().iterrows():
                total = row.get('T-ALL', 0) + row.get('B-ALL', 0)
                q_score.loc[donor, 'p_T'] = row.get('T-ALL', 0)/total if total else np.nan
        p = q_score['p_T'].astype(float)
        truth = clinical_label.reindex(p.index).eq('T/M')
        call = p.ge(.5)
        rows.append(dict(model=name, panel=len(panel),
                         cell_accuracy=float(np.mean(cell_hit)),
                         patient=float(np.mean(pat_hit)),
                         patient_sd=float(np.std(pat_hit)),
                         mpal_auc=float(roc_auc_score(truth.astype(int), p)),
                         mpal_balanced=float((call[truth].mean() + (~call[~truth]).mean())/2)))
    return pd.DataFrame(rows).sort_values('patient', ascending=False).reset_index(drop=True)


CARBON_EDGES = [0, 32, 38, 200]
CARBON_LABELS = ['carbons<=32', 'carbons 33-38', 'carbons>=39']


