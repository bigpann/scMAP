"""Fit within-cell lipid panels and audit selection with reciprocal patient holdout."""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scMAP.xkx.spacem_figures import STYLE


NO_SIGNAL = "No panel signal"
METHODS = ("Centroid", "Ratio profile", "Logistic", "Extra trees")


def _shares(x):
    total = x.sum(axis=1, keepdims=True)
    return np.divide(x, total, out=np.zeros_like(x), where=total > 0)


def _rank_peaks(frame, labels):
    """Alternate between type pairs so that each contributes discriminatory peaks."""
    x = np.log1p(1000 * _shares(frame.to_numpy(dtype=float)))
    usable = np.flatnonzero(np.ptp(x, axis=0) > 0)
    stats = []
    for kind in np.unique(labels):
        values = x[labels == kind][:, usable]
        stats.append((values.mean(axis=0), values.var(axis=0)))
    orders = []
    for (a, av), (b, bv) in combinations(stats, 2):
        effect = abs(a - b) / np.sqrt((av + bv) / 2 + 0.05)
        orders.append(usable[np.argsort(-effect, kind="stable")])
    positions = np.array(orders)
    # Peaks recurring near the top across pairs have priority at the same best rank.
    ranks = np.argsort(np.searchsorted(usable, positions), axis=1)
    sorted_idx = np.lexsort((usable, ranks.mean(axis=0), ranks.min(axis=0)))
    return frame.columns[usable[sorted_idx]].to_list()


def _panel_values(frame, peaks):
    missing = set(peaks) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required m/z columns: {sorted(missing)}")
    x = frame.loc[:, peaks].to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Panel intensities must be finite and nonnegative.")
    return x


def _transform(frame, peaks, method):
    x = _panel_values(frame, peaks)
    observed = x.sum(axis=1) > 0
    share = _shares(x)
    features = np.sqrt(share) if method == "Centroid" else np.log1p(1000 * share)
    return features, observed


def _ratio_reference(values, y, classes):
    detected = values > 0
    logx = np.log2(values, out=np.zeros_like(values), where=detected)
    core = np.argsort(-detected.mean(axis=0), kind="stable")[:3]
    counts = detected[:, core].sum(axis=1)
    offset = np.divide(logx[:, core].sum(axis=1), counts,
                       out=logx.sum(axis=1)/detected.sum(axis=1).clip(1), where=counts > 0)
    centered = (logx-offset[:,None]) * detected
    total = detected.sum(axis=0).clip(1)
    pooled = centered.sum(axis=0)/total
    refs = []
    for kind in classes:
        rows = y == kind
        # Shrink unstable rare-peak estimates toward the pooled training reference.
        refs.append((centered[rows].sum(axis=0) + 5*pooled)/(detected[rows].sum(axis=0) + 5))
    variance = ((centered-pooled)**2 * detected).sum(axis=0)/total
    weight = np.sqrt(detected.mean(axis=0)) / np.maximum(variance,0.25)
    return {"centers":np.stack(refs), "weight":weight}


def _ratio_predict(values, ref, classes):
    detected = values > 0
    logx = np.log2(values, out=np.zeros_like(values), where=detected)
    w = detected * ref["weight"]
    weights = w.sum(axis=1).clip(1e-15)
    distances = []
    for center in ref["centers"]:
        delta = logx-center
        # Remove the cell's free multiplicative scale over its measured peaks.
        offset = (w*delta).sum(axis=1)/weights
        distances.append((w*(delta-offset[:,None])**2).sum(axis=1)/weights)
    pred = classes[np.argmin(distances, axis=0)]
    return np.where(detected.sum(axis=1)>=2, pred, NO_SIGNAL)


def _fit(frame, y, peaks, method, seed):
    classes = np.unique(y)
    if method == "Ratio profile":
        values = _panel_values(frame, peaks)
        signal = (values>0).sum(axis=1)>=2
        if len(np.unique(y[signal])) != len(classes):
            raise ValueError("A training class lacks jointly detected peaks.")
        ref = _ratio_reference(values[signal],y[signal],classes)
        return {"method":method,"mz":list(peaks),"classes":classes,"estimator":ref}
    x, signal = _transform(frame, peaks, method)
    # All-zero cells have no composition; record them as unassigned on prediction.
    if len(np.unique(y[signal])) != len(classes):
        raise ValueError("A training class has no measurable panel signal.")
    if method == "Centroid":
        estimator = np.stack([x[signal & (y == k)].mean(axis=0) for k in classes])
    elif method == "Logistic":
        estimator = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, class_weight="balanced",
                                                                        max_iter=500))
        estimator.fit(x[signal], y[signal])
    else:
        estimator = ExtraTreesClassifier(n_estimators=64, min_samples_leaf=4, max_features="sqrt",
                                         class_weight="balanced", random_state=seed, n_jobs=2)
        estimator.fit(x[signal], y[signal])
    return {"method":method, "mz":list(peaks), "classes":classes, "estimator":estimator}


def predict_panel(model, frame):
    """Predict a cell-by-m/z DataFrame; extra peaks are ignored."""
    if model["method"] == "Ratio profile":
        values = _panel_values(frame, model["mz"])
        pred = _ratio_predict(values,model["estimator"],model["classes"])
        return pd.Series(pred,index=frame.index,name="predicted")
    x, signal = _transform(frame, model["mz"], model["method"])
    if model["method"] == "Centroid":
        centers = model["estimator"]
        dist = (centers**2).sum(axis=1)[None, :] - 2 * x @ centers.T
        predictions = model["classes"][dist.argmin(axis=1)]
    else:
        predictions = model["estimator"].predict(x)
    return pd.Series(np.where(signal, predictions, NO_SIGNAL), index=frame.index, name="predicted")


def _candidates(train, y, test, true_y, sizes, seed, keep=False):
    ranking = _rank_peaks(train, y)
    classes = np.unique(y)
    rows, predictions, panels = [], {}, {}
    for k in sizes:
        peaks = ranking[:k] if k != "all" else ranking
        if not peaks:
            raise ValueError("No varying peaks available in the training data.")
        for method in METHODS:
            model = _fit(train, y, peaks, method, seed)
            pred = predict_panel(model, test)
            rows.append({"method":method,"size":str(k),"actual_size":len(peaks),
                         "macro_f1":f1_score(true_y,pred,labels=classes,average="macro",zero_division=0),
                         "balanced_accuracy":recall_score(true_y,pred,labels=classes,average="macro",zero_division=0)})
            if keep:
                predictions[method,str(k)] = pred
                panels[method,str(k)] = peaks
    return pd.DataFrame(rows), predictions, panels


def _leaderboard(metrics):
    t = metrics.groupby(["method","size"],as_index=False,sort=False).agg(
        mean_f1=("macro_f1","mean"), worst_f1=("macro_f1","min"),
        balanced_accuracy=("balanced_accuracy","mean"), mean_peaks=("actual_size","mean"))
    return t.sort_values(["mean_f1","worst_f1","mean_peaks"],ascending=[False,False,True],kind="stable")


def evaluate_panels(expr, labels, sizes, anchor=760.5851, include_pbmc=False, seed=42):
    """Nested selection for performance estimation plus a separate final candidate search."""
    if not expr.index.equals(labels.index):
        raise ValueError("Sample labels and intensities are misaligned.")
    if not sizes or any(k != "all" and (not isinstance(k,int) or k < 2) for k in sizes):
        raise ValueError("Use peak counts of at least two, or 'all'.")
    patients = sorted(labels.patient.unique())
    if len(patients) != 2:
        raise ValueError("The reciprocal design expects exactly two patients.")
    x = expr.drop(columns=[anchor],errors="ignore")
    known = pd.Series(True,index=labels.index) if include_pbmc else labels.cell_type.ne("PBMC")
    folds, inner_rows, nested, selected, outer_panels = [], [], [], [], []
    outer_predictions = {}
    with threadpool_limits(limits=1):
        for p in patients:
            tr = known & labels.patient.ne(p)
            te = known & labels.patient.eq(p)
            train, test = x.loc[tr], x.loc[te]
            y, ty = labels.loc[tr,"cell_type"].to_numpy(), labels.loc[te,"cell_type"].to_numpy()
            inner = []
            # Contiguous folds within each sample's original row order.
            for fold,(a,b) in enumerate(StratifiedKFold(n_splits=3,shuffle=False).split(train,y),1):
                metrics,_,_ = _candidates(train.iloc[a],y[a],train.iloc[b],y[b],sizes,seed)
                inner.append(metrics.assign(fold=fold))
            validation = pd.concat(inner)
            inner_rows.append(validation.assign(held_patient=p))
            chosen = _leaderboard(validation).iloc[0]
            metrics,preds,panels = _candidates(train,y,test,ty,sizes,seed,keep=True)
            folds.append(metrics.assign(held_patient=p))
            key = chosen.method,chosen["size"]
            nested.append(labels.loc[te].assign(predicted=preds[key],method=key[0],size=key[1]))
            selected.append({"held_patient":p,"method":key[0],"size":key[1],"inner_macro_f1":chosen.mean_f1})
            outer_predictions[p] = preds
            for (method,size),mz in panels.items():
                outer_panels.extend((p,method,size,rank,m) for rank,m in enumerate(mz,1))
        metrics = pd.concat(folds,ignore_index=True)
        board = _leaderboard(metrics)
        winner = board.iloc[0]
        key = winner.method,winner["size"]
        winner_oof = pd.concat([outer_predictions[p][key] for p in patients])
        truth = labels.loc[winner_oof.index].assign(predicted=winner_oof)
        ranking = _rank_peaks(x.loc[known],labels.loc[known,"cell_type"].to_numpy())
        peaks = ranking if key[1]=="all" else ranking[:int(key[1])]
        model = _fit(x.loc[known],labels.loc[known,"cell_type"].to_numpy(),peaks,key[0],seed)
        pbmc = pd.DataFrame()
        if not include_pbmc:
            assignments = []
            for p in patients:
                use = known & labels.patient.ne(p)
                mix = labels.cell_type.eq("PBMC") & labels.patient.eq(p)
                if not mix.any():
                    continue
                ranks = _rank_peaks(x.loc[use],labels.loc[use,"cell_type"].to_numpy())
                peaks_p = ranks if key[1]=="all" else ranks[:int(key[1])]
                mod = _fit(x.loc[use],labels.loc[use,"cell_type"].to_numpy(),peaks_p,key[0],seed)
                assignments.append(labels.loc[mix].assign(predicted=predict_panel(mod,x.loc[mix]),
                                                          pooled_model_prediction=predict_panel(model,x.loc[mix])))
            if assignments:
                pbmc = pd.concat(assignments).reset_index()
    return model, {
        "candidate_patient_scores":metrics,"candidate_ranking":board,
        "inner_scores":pd.concat(inner_rows,ignore_index=True),"nested_choices":pd.DataFrame(selected),
        "nested_predictions":pd.concat(nested).reset_index(),"selected_candidate_predictions":truth.reset_index(),
        "outer_panels":pd.DataFrame(outer_panels,columns=["held_patient","method","size","rank","mz"]),
        "pbmc_predictions":pbmc,
    }


def patient_scores(predictions):
    rows=[]
    for p,d in predictions.groupby("patient"):
        classes=sorted(d.cell_type.unique())
        rows.append((p,f1_score(d.cell_type,d.predicted,labels=classes,average="macro",zero_division=0),
                     recall_score(d.cell_type,d.predicted,labels=classes,average="macro",zero_division=0),
                     d.cell_type.eq(d.predicted).mean(),len(d)))
    return pd.DataFrame(rows,columns=["held_patient","macro_f1","balanced_accuracy","accuracy","cells"])


def confusion_figure(predictions, title):
    groups = list(pd.unique(predictions.cell_type))
    display_order = [k for k in ["CD4","CD8","B","NK","Monocyte","PBMC"] if k in groups]
    groups = display_order + sorted(set(groups)-set(display_order))
    columns = groups + ([NO_SIGNAL] if predictions.predicted.eq(NO_SIGNAL).any() else [])
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,2,figsize=(8.65,1.95+.42*len(groups)),sharey=True)
        for ax,(p,d) in zip(axes,predictions.groupby("patient"),strict=True):
            counts=pd.crosstab(d.cell_type,d.predicted).reindex(index=groups,columns=columns,fill_value=0)
            rates=counts.div(counts.sum(axis=1),axis=0)
            ax.imshow(rates,cmap="BuGn",vmin=0,vmax=1,aspect="auto")
            for (i,j),v in np.ndenumerate(rates.to_numpy()):
                ax.text(j,i,f"{v:.0%}",ha="center",va="center",fontsize=7,color="white" if v>.58 else "#23332b")
            ax.set_xticks(range(len(columns)),columns,rotation=36,ha="right")
            ax.set_yticks(range(len(groups)),groups)
            ax.set_title(f"Held-out patient {p}")
            ax.tick_params(length=0)
        axes[0].set_ylabel("Known group")
        fig.suptitle(title,x=.11,ha="left",fontsize=12)
        fig.subplots_adjust(left=.11,right=.98,top=.78,bottom=.25,wspace=.14)
        fig.text(.11,.026,"Columns: predicted group. Winning configuration selected across both directions; each fit uses the other patient.",fontsize=8)
    return fig
