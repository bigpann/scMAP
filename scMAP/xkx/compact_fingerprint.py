"""Select a small ratio panel per target and make one cell-type call per cell."""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scMAP.xkx.predictive_panels import NO_SIGNAL, _rank_peaks, patient_scores
from scMAP.xkx.spacem_figures import STYLE


METHODS = ("Ratio margin", "Profile margin", "Ratio logistic")


def _pair_columns(a, i, j):
    first, second = a[:, i], a[:, j]
    total = first + second
    return np.divide(first, total, out=np.full_like(total, .5), where=total > 0)


def _donor_weights(meta):
    n = meta.groupby(["patient", "cell_type"]).cell_type.transform("size").to_numpy()
    w = 1 / n
    return w / w.mean()


def panel_paths(frame, meta, maximum, min_detection):
    """Greedily cover difficult competitors using consistent pairwise contrasts."""
    design = meta[["patient","cell_type"]].drop_duplicates().sort_values(["patient","cell_type"])
    kinds = np.sort(meta.cell_type.unique())
    masks = [meta.patient.eq(r.patient).to_numpy() & meta.cell_type.eq(r.cell_type).to_numpy()
             for r in design.itertuples()]
    x = frame.to_numpy(dtype=float)
    detected = np.stack([(x[m] > 0).mean(axis=0) for m in masks])
    options = {k: np.flatnonzero(detected[design.cell_type.eq(k)].min(axis=0) >= min_detection)
               for k in kinds}
    observed = np.unique(np.concatenate(list(options.values())))
    if any(len(v)<2 for v in options.values()):
        raise ValueError("A training group has fewer than two sufficiently detected peaks.")
    pairs = np.array(list(combinations(observed, 2)))
    means = np.empty((len(masks), len(pairs)))
    variances = np.empty_like(means)
    for row, mask in enumerate(masks):
        sample = x[mask]
        for start in range(0,len(pairs),128):
            chunk = pairs[start:start+128]
            features = _pair_columns(sample,*chunk.T)
            sl = slice(start,start+len(chunk))
            means[row,sl] = features.mean(axis=0)
            variances[row,sl] = features.var(axis=0)
    paths = {}
    for k in kinds:
        usable = np.isin(pairs,options[k]).all(axis=1)
        edges = pairs[usable]
        effect = []
        target = design.cell_type.eq(k).to_numpy()
        for rival in kinds[kinds != k]:
            rival_rows = design.cell_type.eq(rival).to_numpy()
            a,b = means[target][:,usable],means[rival_rows][:,usable]
            # Across all training patients, retain the gap between non-overlapping
            # intervals of sample means; a sign change receives zero separation.
            gap = np.maximum(0, np.maximum(a.min(axis=0)-b.max(axis=0),b.min(axis=0)-a.max(axis=0)))
            sd = np.sqrt(.5*(variances[target][:,usable].mean(axis=0)+variances[rival_rows][:,usable].mean(axis=0))+.01)
            effect.append(gap/sd)
        sep = np.stack(effect,axis=1)
        def score(s):
            return .7*s.min(axis=-1)+.3*s.mean(axis=-1)
        edge = int(np.argmax(score(sep)))
        picked = list(edges[edge])
        support = sep[edge].copy()
        while len(picked)<min(maximum,len(options[k])):
            proposals = []
            for peak in options[k]:
                if peak in picked:
                    continue
                connects = ((edges[:,0]==peak)&np.isin(edges[:,1],picked)) | ((edges[:,1]==peak)&np.isin(edges[:,0],picked))
                links = sep[connects]
                strength = np.maximum(support,links.max(axis=0))
                proposals.append((score(strength)+.05*score(links.mean(axis=0)),peak,strength))
            _,peak,support = max(proposals,key=lambda item:item[0])
            picked.append(peak)
        paths[k] = list(frame.columns[picked])
    return paths


def _features(x, peaks):
    a = x.loc[:,peaks].to_numpy(dtype=float)
    if not np.isfinite(a).all() or (a<0).any():
        raise ValueError("Expected finite, nonnegative panel intensities.")
    i,j = np.triu_indices(len(peaks),1)
    ratios = _pair_columns(a,i,j)
    sums = a.sum(axis=1,keepdims=True)
    profile = np.sqrt(np.divide(a,sums,out=np.zeros_like(a),where=sums>0))
    return {"ratio": ratios, "profile":profile, "valid":(a>0).sum(axis=1)>=2}


def _fit_binary(z, meta, target, method):
    kinds = np.sort(meta.cell_type.unique())
    y = meta.cell_type.to_numpy()
    w = _donor_weights(meta)
    if method == "Ratio logistic":
        # Balance positive and negative total weight as well as patient/type strata.
        w[y==target] *= len(kinds)-1
        w /= w.mean()
        clf = make_pipeline(StandardScaler(),LogisticRegression(C=.15,max_iter=350))
        clf.fit(z["ratio"],y==target,logisticregression__sample_weight=w)
        return clf
    v = z["profile" if method=="Profile margin" else "ratio"]
    centers = np.stack([np.average(v[y==k],axis=0,weights=w[y==k]) for k in kinds])
    variances = np.stack([np.average((v[y==k]-c)**2,axis=0,weights=w[y==k])
                          for k,c in zip(kinds,centers)])
    scale = variances.mean(axis=0)+.01 if method=="Ratio margin" else np.ones(v.shape[1])
    return centers, scale, np.flatnonzero(kinds==target)[0]


def _score(z, fit, method):
    if method == "Ratio logistic":
        scores = fit.decision_function(z["ratio"])
    else:
        v = z["profile" if method=="Profile margin" else "ratio"]
        centers, scale, target = fit
        distances = np.column_stack([((v-c)**2/scale).mean(axis=1) for c in centers])
        own = distances[:,target].copy()
        distances[:,target] = np.inf
        other = distances.min(axis=1)
        scores = (other-own)/(other+own+1e-12)
    return np.where(z["valid"],scores,-np.inf)


def fit_model(x, meta, paths, config):
    method, sizes = config
    panels = {k: paths[k][:n] for k,n in sizes.items()}
    models = {k:_fit_binary(_features(x,peaks),meta,k,method) for k,peaks in panels.items()}
    return {"method":method,"panels":panels,"models":models}


def predict_compact(model, x):
    groups = list(model["panels"])
    scores = np.column_stack([_score(_features(x,model["panels"][k]),model["models"][k],model["method"]) for k in groups])
    different = np.argmax(scores,axis=1)
    pred = np.array(groups)[different].astype(object)
    pred[np.isneginf(scores).all(axis=1)] = NO_SIGNAL
    return pd.Series(pred,index=x.index,name="predicted")


def _cache_scores(train, meta, test, paths, sizes):
    store = {}
    for kind, path in paths.items():
        for n in sizes:
            z,zt = _features(train,path[:n]),_features(test,path[:n])
            for method in METHODS:
                store[method,kind,n] = _score(zt,_fit_binary(z,meta,kind,method),method)
    return store


def _macro(truth, columns):
    s = np.column_stack(columns)
    n = s.shape[1]
    p = s.argmax(axis=1)
    p[np.isneginf(s).all(axis=1)] = n
    tab = np.bincount((n+1)*truth+p,minlength=n*(n+1)).reshape(n,n+1)
    den = tab.sum(axis=1)+tab.sum(axis=0)[:n]
    return np.mean(2*tab.diagonal()/np.maximum(den,1))


def _tune(folds, groups, sizes, common=False):
    best = None
    tried = []
    for method in METHODS:
        cache = {}
        def metric(ks):
            key=tuple(ks)
            if key not in cache:
                parts=[_macro(y,[scores[method,g,k] for g,k in zip(groups,key)]) for scores,y in folds]
                cache[key] = (float(np.mean(parts)),float(min(parts)),-sum(key))
            return cache[key]
        starts = sorted(([n]*len(groups) for n in sizes),key=metric,reverse=True)[:2]
        for ks in starts:
            while not common:
                old = tuple(ks)
                for i in range(len(ks)):
                    ks = max((ks[:i]+[n]+ks[i+1:] for n in sizes),key=metric)
                if tuple(ks)==old:
                    break
            quality = metric(ks)
            if best is None or quality>best[0]:
                best = quality,(method,dict(zip(groups,ks)))
        for ks,(mean,worst,_) in cache.items():
            tried.append({"method":method,"mean_macro_f1":mean,"worst_macro_f1":worst,
                          **dict(zip(groups,ks))})
    return best[0],best[1],pd.DataFrame(tried)


def _learn(train, meta, sizes, detection):
    """All choices depend only on supplied development cells."""
    groups = np.sort(meta.cell_type.unique())
    patients = meta.patient.unique()
    if len(patients)>1:
        # Feature discovery uses both development donors. Reference centers and
        # logistic coefficients in each tuning direction use only the other donor.
        directions = [(np.flatnonzero(meta.patient.ne(p)),np.flatnonzero(meta.patient.eq(p))) for p in patients]
    else:
        directions = list(StratifiedKFold(n_splits=3,shuffle=False).split(train,meta.cell_type))
    def paths_for(x, m, common):
        if common:
            order = _rank_peaks(x,m.cell_type.to_numpy())[:max(sizes)]
            return {k:order for k in groups}
        return panel_paths(x,m,max(sizes),detection)
    options, grids = [], []
    for common in (True,False):
        strategy = "shared" if common else "type-specific"
        paths = paths_for(train,meta,common)
        folds=[]
        for a,b in directions:
            local = paths if len(patients)>1 else paths_for(train.iloc[a],meta.iloc[a],common)
            scores=_cache_scores(train.iloc[a],meta.iloc[a],train.iloc[b],local,sizes)
            folds.append((scores,np.searchsorted(groups,meta.cell_type.iloc[b].to_numpy())))
        quality, config, tried = _tune(folds,groups,sizes,common)
        grids.append(tried.assign(strategy=strategy))
        union=set(m for k,n in config[1].items() for m in paths[k][:n])
        options.append(((quality[0],quality[1],-len(union)),paths,config,strategy))
    quality, paths, config, strategy = max(options,key=lambda item:item[0])
    model = fit_model(train,meta,paths,config)
    model.update(strategy=strategy,selection_macro_f1=quality[0])
    return model,pd.concat(grids,ignore_index=True)


def audit_compact(expr, labels, sizes=(2,3,4,5,6,8,10), detection=.65, include_pbmc=False):
    if not expr.index.equals(labels.index) or not 0<detection<=1:
        raise ValueError("Invalid cell labels or minimum detection.")
    if not sizes or any(not isinstance(n,int) or n<2 for n in sizes):
        raise ValueError("Specify integer panel sizes of two or more.")
    use = labels.cell_type.ne("PBMC") if not include_pbmc else np.ones(len(labels),dtype=bool)
    meta = labels.loc[use]
    x = expr.loc[use]
    seq=meta.groupby(level="file").cumcount()
    dev=seq < np.floor(.75*meta.groupby(level="file").patient.transform("size"))
    panels, audits, pbmc, tuning = [], {}, [], []
    def record(model, name):
        for k,mzs in model["panels"].items():
            panels.extend((name,model["strategy"],model["method"],k,len(mzs),i,mz) for i,mz in enumerate(mzs,1))
    with threadpool_limits(limits=1):
        model, search = _learn(x[dev],meta[dev],sizes,detection)
        tuning.append(search.assign(fit="delivered"))
        record(model,"delivered")
        audits["reserved_cells"] = meta[~dev].assign(predicted=predict_compact(model,x[~dev])).reset_index()
        parts=[]
        for p in sorted(meta.patient.unique()):
            test=meta.patient.eq(p)
            single, search=_learn(x[~test],meta[~test],sizes,detection)
            tuning.append(search.assign(fit=f"test_patient_{p}"))
            record(single,f"test_patient_{p}")
            parts.append(meta[test].assign(predicted=predict_compact(single,x[test])))
            if not include_pbmc:
                mix=labels.patient.eq(p)&labels.cell_type.eq("PBMC")
                pbmc.append(labels[mix].assign(predicted=predict_compact(single,expr[mix]),
                                             delivered_prediction=predict_compact(model,expr[mix])))
        audits["unseen_patient"]=pd.concat(parts).reset_index()
    for name in ("reserved_cells","unseen_patient"):
        audits[name+"_scores"]=patient_scores(audits[name])
    audits["panels"]=pd.DataFrame(panels,columns=["fit","strategy","method","target","n_peaks","position","mz"])
    audits["tuning_candidates"]=pd.concat(tuning,ignore_index=True)
    if pbmc:
        audits["pbmc_assignments"]=pd.concat(pbmc).reset_index()
    return model,audits


def validation_figure(audits, title):
    data = audits["unseen_patient"]
    groups = [k for k in ("CD4","CD8","B","NK","Monocyte","PBMC") if k in set(data.cell_type)]
    groups += sorted(set(data.cell_type)-set(groups))
    preds = groups + ([NO_SIGNAL] if any(audits[key].predicted.eq(NO_SIGNAL).any()
                      for key in ("reserved_cells","unseen_patient")) else [])
    with plt.rc_context(STYLE):
        fig,axs=plt.subplots(2,2,figsize=(8.2,6.7),sharex=True,sharey=True)
        for i,(key,label) in enumerate([("reserved_cells","Reserved cells"),("unseen_patient","Unseen patient")]):
            for ax,(p,d) in zip(axs[i],audits[key].groupby("patient"),strict=True):
                tab=pd.crosstab(d.cell_type,d.predicted).reindex(index=groups,columns=preds,fill_value=0)
                values=tab.div(tab.sum(axis=1),axis=0).to_numpy()
                ax.imshow(values,aspect="auto",cmap="BuGn",vmin=0,vmax=1)
                for (a,b),v in np.ndenumerate(values):
                    ax.text(b,a,f"{v:.0%}",ha="center",va="center",fontsize=7,color="white" if v>.6 else "#27372e")
                ax.set_title(f"{label}  ·  patient {p}")
                ax.set_xticks(range(len(preds)),preds,rotation=35,ha="right")
                ax.set_yticks(range(len(groups)),groups)
                ax.tick_params(length=0)
            axs[i,0].set_ylabel("Known group")
        fig.subplots_adjust(left=.11,right=.98,top=.88,bottom=.16,hspace=.27,wspace=.12)
        fig.suptitle(title,x=.11,ha="left",fontsize=12)
        fig.text(.11,.015,"Columns: predicted group. Top: last quarter of each sample. Bottom: entire patient excluded from selection and fitting.",fontsize=7.7)
    return fig
