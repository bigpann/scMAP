"""Reciprocal patient comparisons for every observed xkx sample group."""

from itertools import combinations

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from scMAP.xkx.spacem_figures import STYLE


def _design(labels):
    design = labels.groupby(level="file").first()
    patients = sorted(design.patient.unique())
    types = set(design.cell_type)
    groups = [k for k in ["CD4", "CD8", "B", "NK", "Monocyte"] if k in types]
    groups += sorted(types - set(groups) - {"PBMC"})
    if "PBMC" in types:
        groups.append("PBMC")
    names = design.reset_index().pivot(index="patient", columns="cell_type", values="file").loc[patients,groups]
    if len(patients) != 2 or len(groups) < 2 or names.isna().any().any():
        raise ValueError("Expected two patients and one file per patient and observed group.")
    return groups, patients, names


def search_all_groups(expr, labels, anchor, size, joint, tolerance, prevalence):
    if not labels.index.equals(expr.index) or not isinstance(size, int) or size < 2:
        raise ValueError("Check cell alignment and the requested panel size.")
    if not 0 < joint <= 1 or not 0 < prevalence <= 1 or tolerance <= 1:
        raise ValueError("Invalid fingerprint thresholds.")
    groups, patients, names = _design(labels)
    detection = expr.gt(0).groupby(level="file").mean().min()
    peaks = sorted(m for m in expr if m != anchor and detection[m] >= joint)
    files = names.to_numpy().ravel()
    with np.errstate(divide="ignore"):
        logs = [np.log2(expr.loc[f, peaks].to_numpy()) for f in files]
    limit = np.log2(tolerance)
    records = []
    ng = len(groups)
    for cols in combinations(range(len(peaks)), size):
        subset = [a[:, cols] for a in logs]
        valid = [a[np.isfinite(a).all(axis=1)] for a in subset]
        coverage = np.array([len(v)/len(a) for v,a in zip(valid,subset)]).reshape(2,ng)
        if coverage.min() < joint:
            continue
        centered = [v-v.mean(axis=1,keepdims=True) for v in valid]
        centers = [np.median(v,axis=0) for v in centered]
        panel = tuple(peaks[c] for c in cols)
        for i, target in enumerate(groups):
            fractions, margins = [], []
            for d in range(2):
                ref = centers[(1-d)*ng+i]
                rates = np.array([np.mean(np.ptp(v-ref,axis=1) <= limit)
                                  for v in centered[d*ng:(d+1)*ng]])
                fractions.append(rates[i] * coverage[d,i])
                margins.append(rates[i] - np.delete(rates,i).max())
            records.append((panel,target,min(fractions),min(margins),coverage.min()))
    result = pd.DataFrame(records, columns=["panel","target","min_match_all_cells","min_advantage_detected","min_joint_detection"])
    result["shared"] = result.min_match_all_cells.ge(prevalence)
    result["distinct"] = result.shared & result.min_advantage_detected.gt(0)
    return result, peaks, groups


def select_panels(results):
    best = results.sort_values(["distinct","shared","min_advantage_detected","min_match_all_cells"],
                               ascending=False,kind="stable").drop_duplicates("target")
    if best.empty:
        return best, None
    scores = results.groupby("panel",sort=False).agg(
        groups_passing=("distinct","sum"), groups_shared=("shared","sum"),
        weakest_margin=("min_advantage_detected","min"), weakest_coverage=("min_match_all_cells","min"))
    common = scores.sort_values(list(scores),ascending=False,kind="stable").index[0]
    return best, common


def panel_details(expr, labels, panel, targets, tolerance):
    groups, patients, names = _design(labels)
    valid, total = {}, {}
    for f in names.to_numpy().ravel():
        a = expr.loc[f,list(panel)].to_numpy()
        total[f] = len(a)
        v = np.log2(a[(a>0).all(axis=1)])
        valid[f] = v-v.mean(axis=1,keepdims=True)
    ratios, matches = [], []
    for target in targets:
        for i, p in enumerate(patients):
            ref = np.median(valid[names.at[p,target]],axis=0)
            ratios.extend((panel,target,p,m,r) for m,r in zip(panel,2**(ref-ref[0])))
            test = patients[1-i]
            for g in groups:
                f = names.at[test,g]
                v = valid[f]
                count = int((np.ptp(v-ref,axis=1)<=np.log2(tolerance)).sum())
                matches.append((panel,target,p,test,g,len(v),total[f],count,count/len(v),count/total[f]))
    return (pd.DataFrame(ratios,columns=["panel","target","patient","mz","relative_intensity"]),
            pd.DataFrame(matches,columns=["panel","target","reference_patient","test_patient","group","joint_cells","all_cells","matches","match_detected","match_all_cells"]))


def group_heatmap(matches, groups, title):
    patients = sorted(matches.test_patient.unique())
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1,2,figsize=(8.1,1.9+0.41*len(groups)),sharey=True)
        for ax,p in zip(axes,patients):
            rates = matches.loc[matches.test_patient.eq(p)].pivot(index="target",columns="group",values="match_detected").loc[groups,groups]
            ax.imshow(rates,cmap="BuGn",vmin=0,vmax=1,aspect="auto")
            for (y,x),value in np.ndenumerate(rates.to_numpy()):
                ax.text(x,y,f"{value:.1%}",ha="center",va="center",fontsize=8,color="white" if value>.6 else "#222222")
                if x==y:
                    ax.add_patch(Rectangle((x-.48,y-.48),.96,.96,fill=False,edgecolor="#2a3540",lw=1.15))
            ax.set_xticks(range(len(groups)),groups,rotation=35,ha="right")
            ax.set_yticks(range(len(groups)),groups)
            ax.tick_params(length=0)
            ax.set_title(f"Test cells: patient {p}")
        axes[0].set_ylabel("Reference fingerprint")
        fig.subplots_adjust(left=.12,right=.98,top=.79,bottom=.24,wspace=.13)
        fig.suptitle(title,x=.12,ha="left",fontsize=12)
        fig.text(.12,.024,"Columns: observed sample groups. Fraction matched among jointly detected cells. PBMC is a mixed sample.",fontsize=8)
    return fig


def ratio_profiles(ratios, groups):
    """Display each group's selected peak intensities relative to its first peak."""
    with plt.rc_context(STYLE):
        rows = (len(groups)+2)//3
        fig, axes = plt.subplots(rows,3,squeeze=False,figsize=(8.7,1.0+2.15*rows),sharey=True)
        for ax,target in zip(axes.flat,groups):
            sub = ratios.loc[ratios.target.eq(target)]
            for j,(p,values) in enumerate(sub.groupby("patient",sort=True)):
                x=np.arange(len(values))
                ax.plot(x,values.relative_intensity,marker=("o","s")[j],color=("#387b9b","#af6242")[j],
                        lw=1.2,ms=4,label=f"Patient {p}")
            ax.set_yscale("log",base=2)
            ax.set_xticks(x,[f"{m:.4f}" for m in values.mz],rotation=16)
            ax.set_title(target)
        for ax in list(axes.flat)[len(groups):]: ax.set_visible(False)
        fig.legend(*axes.flat[0].get_legend_handles_labels(),ncol=2,loc="upper right",bbox_to_anchor=(.98,.99))
        fig.suptitle("Typical within-cell ratios by sample group",x=.09,ha="left",fontsize=12)
        fig.text(.015,.48,"Intensity relative to first peak",rotation=90,va="center",fontsize=8)
        fig.text(.09,.022,"Peak sets vary by group; the first m/z in each panel is set to 1. The vertical scale is shared.",fontsize=8)
        fig.subplots_adjust(left=.09,right=.98,bottom=.16,top=.85,wspace=.22,hspace=.62)
    return fig


def composition_scatter(expr, labels, panel):
    groups, patients, names = _design(labels)
    points = {}
    for f in names.to_numpy().ravel():
        a = expr.loc[f,list(panel)].to_numpy()
        v = a[(a>0).all(axis=1)]
        if len(panel)==2:
            points[f] = np.log2(v[:,1]/v[:,0])
        else:
            points[f] = np.log2(v[:,1:3]/v[:,:1])
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(2,len(groups),figsize=(1.75*len(groups)+.6,4.65),sharex=True,sharey=True)
        for i,p in enumerate(patients):
            for j,g in enumerate(groups):
                ax=axes[i,j]
                v=points[names.at[p,g]]
                if len(panel)==2:
                    ax.hist(v,bins=np.linspace(min(a.min() for a in points.values()),max(a.max() for a in points.values())+1e-8,40),color="#41818b",density=True)
                else:
                    ax.scatter(*v.T,s=3,c="#326c87",alpha=.25,linewidth=0,rasterized=True)
                    ax.scatter(*np.median(v,axis=0),marker="D",s=21,c="#dc914e",edgecolor="#563524",linewidth=.6)
                if not i:ax.set_title(g,fontsize=9)
                if not j:ax.set_ylabel(f"Patient {p}",weight="bold")
                ax.tick_params(labelsize=7)
        fig.subplots_adjust(left=.075,right=.985,bottom=.23,top=.82,wspace=.13,hspace=.24)
        fig.suptitle("Within-cell composition across all observed groups",x=.075,ha="left",fontsize=13)
        caption=f"Horizontal: log2({panel[1]:.4f} / {panel[0]:.4f})."
        if len(panel)>2:
            caption+=f"  Vertical: log2({panel[2]:.4f} / {panel[0]:.4f}).  Dots: cells; diamonds: medians."
        else:
            caption+="  Vertical: cell density."
        fig.text(.075,.045,caption,fontsize=8)
    return fig
