"""Descriptive, reciprocal patient comparisons of single-cell lipid compositions."""

from itertools import combinations

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd

from scMAP.xkx.spacem_figures import STYLE


def fingerprint_search(expr, labels, anchor_mz=760.5851, size=3, min_joint=0.70,
                       tolerance=1.5, min_match=0.50):
    if not expr.index.equals(labels.index):
        raise ValueError("Cell indices must match.")
    if size < 2 or not isinstance(size, int) or not 0 < min_joint <= 1 or tolerance <= 1 or not 0 < min_match <= 1:
        raise ValueError("Check panel size, coverage, tolerance and match thresholds.")
    files = labels.groupby(level="file").first().query("cell_type != 'PBMC'")
    kinds = list(files.cell_type.unique())
    targets = {k: [k] for k in kinds}
    if {"CD4", "CD8"}.issubset(kinds):
        targets["T"] = ["CD4", "CD8"]
    detected = expr.gt(0).groupby(level="file").mean().loc[files.index]
    peaks = sorted(p for p in expr if p != anchor_mz and detected[p].min() >= min_joint)
    if len(peaks) < size:
        raise ValueError("Too few peaks meet the detection threshold for this panel size.")
    arrays = [expr.loc[f, peaks].to_numpy() for f in files.index]
    with np.errstate(divide="ignore"):
        logs = [np.log2(a) for a in arrays]
    types = files.cell_type.to_numpy()
    donors = files.patient.astype(str).to_numpy()
    patients = sorted(set(donors))
    if len(patients) != 2:
        raise ValueError("Expected two patient samples per purified type.")
    comparisons = {}
    for target, members in targets.items():
        member = np.isin(types, members)
        comparisons[target] = [(np.where((donors != p) & member)[0],
                                np.where((donors == p) & member)[0],
                                np.where((donors == p) & ~member)[0]) for p in patients]
    records = []
    limit = np.log2(tolerance)
    for cols in combinations(range(len(peaks)), size):
        sub = [a[:, cols] for a in logs]
        valid = [v[np.isfinite(v).all(axis=1)] for v in sub]
        coverage = np.array([len(v)/len(a) for v, a in zip(valid, sub)])
        if coverage.min() < min_joint:
            continue
        # Every coordinate is formed inside one cell. Equal weighting of CD4 and CD8.
        centered = [a - a.mean(axis=1, keepdims=True) for a in valid]
        centres = np.array([np.median(v, axis=0) for v in centered])
        mzs = tuple(peaks[c] for c in cols)
        for target, checks in comparisons.items():
            margins, fractions = [], []
            for source, within, other in checks:
                ref = centres[source].mean(axis=0)
                def fraction(i):
                    # The range of the differences is the maximum error over every log-ratio.
                    return np.mean(np.ptp(centered[i] - ref, axis=1) <= limit)
                hits = np.array([fraction(i) for i in within])
                margins.append(hits.min() - max(fraction(i) for i in other))
                fractions.append((hits * coverage[within]).min())
            records.append((mzs, target, min(fractions), min(margins), coverage.min()))
    results = pd.DataFrame(records, columns=["panel", "target", "min_match_all_cells",
                                             "min_advantage_detected", "min_joint_detection"])
    results["shared"] = results.min_match_all_cells.ge(min_match)
    results["distinct"] = results.shared & results.min_advantage_detected.gt(0)
    return results, peaks


def choose_fingerprints(results):
    """Keep a common panel for T/B and separately report the best panel per target."""
    if results.empty:
        return results.copy(), None
    ordered = results.sort_values(["distinct", "shared", "min_advantage_detected", "min_match_all_cells"],
                                  ascending=False, kind="stable")
    best = ordered.drop_duplicates("target").copy()
    tb = results.loc[results.target.isin(["T", "B"])]
    if tb.target.nunique() != 2:
        return best, None
    # Prioritize shared coverage in both types before the weakest separation.
    common = tb.groupby("panel")[["distinct", "shared", "min_advantage_detected", "min_match_all_cells"]].min()
    return best, common.sort_values(list(common), ascending=False, kind="stable").index[0]


def fingerprint_detail(expr, labels, panel, targets, tolerance):
    files = labels.groupby(level="file").first()
    coords, centres = {}, {}
    for name in files.index:
        a = expr.loc[name, list(panel)].to_numpy()
        v = np.log2(a[(a > 0).all(axis=1)])
        coords[name] = v - v.mean(axis=1, keepdims=True)
        if len(v):
            centres[name] = np.median(coords[name], axis=0)
    rows, ratios = [], []
    for target in targets:
        member = files.cell_type.isin(["CD4", "CD8"] if target == "T" else [target])
        for patient in sorted(files.patient.unique()):
            src = files.index[member & files.patient.eq(patient)]
            ref = np.mean([centres[f] for f in src], axis=0)
            ratio = 2**(ref-ref[0])
            ratios.extend((target, patient, mz, x) for mz, x in zip(panel, ratio))
            for f, row in files[files.patient.ne(patient)].iterrows():
                v = coords[f]
                matches = int((np.ptp(v - ref, axis=1) <= np.log2(tolerance)).sum())
                total = len(expr.loc[f])
                rows.append((target, patient, row.patient, f, row.cell_type, total, len(v), matches,
                             len(v)/total, matches/total, matches/len(v) if len(v) else np.nan))
    return (pd.DataFrame(rows, columns=["target", "reference_patient", "test_patient", "file", "cell_type",
                                        "cells", "joint_cells", "matched_cells", "joint_detection",
                                        "match_all_cells", "match_detected"]),
            pd.DataFrame(ratios, columns=["target", "patient", "mz", "relative_intensity"]))


def fingerprint_figure(expr, labels, panel, detail, ratios, targets):
    kinds = [k for k in ["CD4", "CD8", "B", "NK", "Monocyte", "PBMC"] if k in set(labels.cell_type)]
    patients = sorted(labels.patient.unique())
    colors = ["#387b9b", "#af6242"]
    values = ratios.relative_intensity
    low = min(values.min()*0.90, 0.95)
    high = max(values.max()*1.10, 1.05)
    tick_values = np.exp2(np.arange(np.floor(np.log2(low)*2), np.ceil(np.log2(high)*2)+1)/2)
    if len(tick_values)>8:
        tick_values = tick_values[::int(np.ceil(len(tick_values)/8))]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(targets), 2, squeeze=False, figsize=(8.8, 0.9+2.55*len(targets)),
                                 gridspec_kw={"width_ratios":[1,1.12]})
        for i,target in enumerate(targets):
            ax, heat = axes[i]
            for j,patient in enumerate(patients):
                r = ratios.query("target == @target and patient == @patient").relative_intensity.to_numpy()
                ax.plot(np.arange(len(panel))+0.055*j, r, marker=["o","s"][j], lw=1.3,
                        color=colors[j], label=f"Patient {patient}", markersize=4)
            ax.set_yscale("log", base=2)
            ax.set_ylim(low, high)
            ax.yaxis.set_major_locator(FixedLocator(tick_values[(tick_values>=low)&(tick_values<=high)]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:.3g}"))
            ax.set_xticks(np.arange(len(panel)), [f"{p:.4f}" for p in panel], rotation=15)
            ax.set(xlabel="m/z", ylabel="Relative intensity", title=f"{target} fingerprint")
            ax.legend(fontsize=7, loc="best")
            a = detail.query("target == @target").pivot(index="test_patient", columns="cell_type", values="match_detected").loc[patients,kinds]
            heat.imshow(a, cmap="BuGn", vmin=0,vmax=1,aspect="auto")
            for (y,x),v in np.ndenumerate(a.to_numpy()):
                heat.text(x,y,f"{v:.0%}" if np.isfinite(v) else "–", ha="center",va="center",
                          color="white" if v>.59 else "#192e2a", fontsize=9)
            heat.set_xticks(range(len(kinds)), kinds, rotation=26, ha="right")
            heat.set_yticks(range(len(patients)), [f"Patient {p}" for p in patients])
            heat.set_title(f"Cells matching the other patient's {target} profile")
            heat.tick_params(length=0)
        fig.subplots_adjust(left=.10,right=.98,bottom=.17,top=.90,hspace=.85,wspace=.42)
        fig.text(.10,.035,"Left: typical within-cell proportions. Right: fraction among cells with all panel peaks detected.",fontsize=8)
    return fig


def ternary_cells(expr, labels, panel):
    if len(panel)!=3:
        raise ValueError("A ternary plot requires three peaks.")
    kinds = [k for k in ["CD4","CD8","B","NK","Monocyte"] if k in set(labels.cell_type)]
    files = labels.groupby(level="file").first()
    vertices = np.array([[0,0],[1,0],[.5,np.sqrt(3)/2]])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2,len(kinds),figsize=(2.0*len(kinds),4.7),squeeze=False)
        for row,p in enumerate(sorted(files.patient.unique())):
            for col,kind in enumerate(kinds):
                ax = axes[row,col]
                name = files.index[files.cell_type.eq(kind)&files.patient.eq(p)][0]
                a = expr.loc[name,list(panel)].to_numpy()
                valid = a[(a>0).all(axis=1)]
                xy = (valid/valid.sum(axis=1,keepdims=True)) @ vertices
                ax.plot(*vertices[[0,1,2,0]].T,lw=.6,color="#777777")
                ax.scatter(*xy.T,s=3,alpha=.22,linewidth=0,color="#286789",rasterized=True)
                if len(xy):
                    ax.scatter(*xy.mean(axis=0),s=20,marker="D",edgecolor="#602d20",color="#ed9d62",lw=.6)
                ax.set_aspect("equal")
                ax.axis("off")
                ax.set_title(f"{kind}  ·  P{p}",fontsize=9)
                ax.text(.5,-.09, f"{len(valid)}/{len(a)} cells",ha="center",fontsize=7)
        fig.subplots_adjust(left=.035,right=.98,bottom=.15,top=.88,wspace=.12,hspace=.25)
        fig.suptitle("Single-cell lipid composition",x=.035,ha="left",fontsize=13)
        fig.text(.035,.035,f"Vertices (100%): left {panel[0]:.4f}   |   right {panel[1]:.4f}   |   top {panel[2]:.4f}.   Each dot is a cell; diamonds are sample means.",fontsize=8)
    return fig
