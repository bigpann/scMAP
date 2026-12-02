"""Compare within-file and across-patient CD4 recall using the same centroid rule."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from scMAP.xkx.predictive_panels import _fit, _transform, predict_panel


def cd4_reference_check(expr, labels, panels):
    donors = sorted(labels.patient.unique())
    pure = labels.cell_type.ne("PBMC")
    rows, differences = [], []
    for p in donors:
        selection = panels.held_patient.astype(str).eq(str(p)) & panels.method.eq("Centroid")
        sizes = panels.loc[selection]
        if sizes.empty:
            raise ValueError("The CD4 reference check requires centroid panel results.")
        size = "all" if sizes["size"].astype(str).eq("all").any() else sizes.groupby("size").size().idxmax()
        peaks = sizes.loc[sizes["size"].astype(str).eq(str(size))].sort_values("rank").mz.tolist()
        test = pure & labels.patient.eq(p)
        train = pure & labels.patient.ne(p)
        x, y = expr.loc[test], labels.loc[test, "cell_type"].to_numpy()
        model = _fit(expr.loc[train], labels.loc[train, "cell_type"].to_numpy(), peaks, "Centroid", 42)
        across = predict_panel(model, x)
        inside = pd.Series(index=x.index, dtype=object)
        for a, b in StratifiedKFold(n_splits=3, shuffle=False).split(x, y):
            local = _fit(x.iloc[a], y[a], peaks, "Centroid", 42)
            inside.iloc[b] = predict_panel(local, x.iloc[b]).to_numpy()
        cd4 = y == "CD4"
        coords, signal = _transform(x, peaks, "Centroid")
        center = coords[cd4 & signal].mean(axis=0)
        ref = pd.DataFrame(model["estimator"], index=model["classes"], columns=peaks)
        gap = ref.sub(center,axis=1).pow(2)
        dist = np.sqrt(gap.sum(axis=1))
        rows.append(dict(patient=p, peaks=len(peaks), cd4_cells=int(cd4.sum()),
                         within_correct=int(inside[cd4].eq("CD4").sum()),
                         cross_correct=int(across[cd4].eq("CD4").sum()),
                         within_recall=inside[cd4].eq("CD4").mean(), cross_recall=across[cd4].eq("CD4").mean(),
                         median_detected=x.loc[cd4,peaks].gt(0).sum(axis=1).median(),
                         same_patient_cd8_distance=np.linalg.norm(center-coords[(y=="CD8") & signal].mean(axis=0)),
                         other_patient_cd4_distance=dist["CD4"], closest_other_patient_group=dist.idxmin()))
        for mz in gap.loc["CD4"].nlargest(5).index:
            j = peaks.index(mz)
            differences.append(dict(patient=p, mz=mz, cd4_detection=x.loc[cd4,mz].gt(0).mean(),
                                    cd4_median_percent=100*np.median(coords[cd4,j]**2),
                                    cd8_median_percent=100*np.median(coords[y=="CD8",j]**2),
                                    fraction_of_squared_cd4_shift=gap.at["CD4",mz]/gap.loc["CD4"].sum()
                                    if gap.loc["CD4"].sum() else 0.0))
    return pd.DataFrame(rows), pd.DataFrame(differences)
