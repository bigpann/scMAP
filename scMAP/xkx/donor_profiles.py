"""Compare xkx lipid profiles across patients without using UMAP for inference."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from scMAP.plot.io import load_per_file_norm_dir


def load_xkx_export(output_dir: str | Path, norm: str = "gmean"):
    """Return the exported cell × m/z matrix and file, cell type and patient labels."""
    matrices = load_per_file_norm_dir(output_dir, norm=norm)
    first_columns = next(iter(matrices.values())).columns
    for name, matrix in matrices.items():
        if matrix.empty or not matrix.index.is_unique or not matrix.columns.equals(first_columns):
            raise ValueError(f"{name}: expected a nonempty matrix with unique cells and shared m/z.")
    expr = pd.concat(matrices, names=["file", "cell"])
    values = expr.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values.sum(axis=1) <= 0).any():
        raise ValueError(f"{norm}: expected finite nonnegative intensities and a positive row sum.")
    samples = expr.index.to_frame(index=False)["file"].str.rsplit("_", n=1, expand=True)
    if samples.shape[1] != 2 or samples[0].eq("").any() or not samples[1].isin(["1", "2"]).all():
        raise ValueError("Expected xkx file names of the form <cell type>_1 or <cell type>_2.")
    labels = pd.DataFrame(
        {"cell_type": samples[0].to_numpy(), "patient": samples[1].to_numpy()},
        index=expr.index,
    )
    design = labels.drop_duplicates()
    if len(design) != 2 * labels["cell_type"].nunique() or "PBMC" not in labels["cell_type"].values:
        raise ValueError("Expected one file per cell type and patient, including both PBMC files.")
    return expr, labels


def relative_abundance(expr: pd.DataFrame) -> pd.DataFrame:
    """Close each cell to unit sum over the supplied m/z panel."""
    total = expr.sum(axis=1)
    if (total <= 0).any():
        raise ValueError("Each cell must have a positive total intensity.")
    return expr.div(total, axis=0)


def _clr(shares: pd.DataFrame, floor: float = 1e-5) -> pd.DataFrame:
    logged = np.log2(shares.clip(lower=floor))
    return logged.sub(logged.mean(axis=1), axis=0)


def sample_profiles(expr: pd.DataFrame, labels: pd.DataFrame, min_detection: float = 0.70):
    """Compare patient × type profiles using RMS log2-ratio (scaled Aitchison) distance."""
    pure = labels["cell_type"] != "PBMC"
    detection = expr.loc[pure].gt(0).groupby(level="file").mean()
    panel = detection.columns[detection.min(axis=0) >= min_detection]
    if len(panel) < 2:
        raise ValueError("Fewer than two m/z pass the purified-file detection threshold.")
    # Equal weight per cell, then reclose the selected panel at sample level.
    profiles = relative_abundance(relative_abundance(expr).groupby(level="file").mean()[panel])
    clr = _clr(profiles)
    distances = pd.DataFrame(
        cdist(clr, clr) / np.sqrt(len(panel)), index=profiles.index, columns=profiles.index,
    )
    file_labels = labels.groupby(level="file").first()
    matches = []
    for name in profiles.index:
        kind, patient = file_labels.loc[name]
        if kind == "PBMC":
            continue
        other = file_labels[(file_labels["patient"] != patient) & (file_labels["cell_type"] != "PBMC")]
        ranked = distances.loc[name, other.index].sort_values()
        same = other.index[other["cell_type"].eq(kind)][0]
        nearest_different = ranked.drop(same).index[0]
        matches.append({
            "file": name,
            "cell_type": kind,
            "same_type_distance": ranked[same],
            "same_type_rank": ranked.index.get_loc(same) + 1,
            "nearest_different_type": nearest_different,
            "nearest_different_distance": ranked[nearest_different],
        })
    return profiles, distances, pd.DataFrame(matches)


def reproducible_ratios(
    expr: pd.DataFrame,
    labels: pd.DataFrame,
    min_joint_detection: float = 0.70,
    min_effect: float = 0.25,
) -> pd.DataFrame:
    """Rank candidate ratios with a shared type contrast across both patients.

    Contrast is the type's median log2 ratio minus the median of the other
    purified type medians within that patient. For T, both CD4 and CD8 must
    pass against the same non-T reference. Both peaks must be detected in at
    least the stated fraction of cells in every purified sample.
    """
    purified = expr.loc[labels["cell_type"] != "PBMC"]
    by_file = purified.groupby(level="file")
    detection = purified.gt(0).groupby(level="file").mean()
    panel = detection.columns[detection.min(axis=0) >= min_joint_detection]
    targets = {kind: [kind] for kind in labels["cell_type"].unique() if kind != "PBMC"}
    if {"CD4", "CD8"} <= targets.keys() and "T" not in targets:
        targets["T"] = ["CD4", "CD8"]
    records = []
    for numerator, denominator in combinations(panel, 2):
        medians = {}
        fractions = []
        for name, matrix in by_file:
            pair = matrix[[numerator, denominator]]
            detected = pair.gt(0).all(axis=1)
            fraction = float(detected.mean())
            if fraction < min_joint_detection:
                break
            fractions.append(fraction)
            ratio = np.log2(pair.loc[detected, numerator]) - np.log2(pair.loc[detected, denominator])
            medians[tuple(labels.loc[name].iloc[0])] = float(ratio.median())
        else:
            values = pd.Series(medians).unstack()
            for kind, members in targets.items():
                block = values.loc[members]
                contrasts = block - values.drop(index=members).median()
                sign = float(np.sign(contrasts.iloc[0]["1"]))
                signed_effect = (contrasts * sign).min()
                if sign == 0 or signed_effect.min() < min_effect:
                    continue
                gap = (block["1"] - block["2"]).abs().max()
                margin = float(signed_effect.min() - gap)
                if margin <= 0:
                    continue
                records.append({
                    "cell_type": kind,
                    "numerator_mz": numerator if sign > 0 else denominator,
                    "denominator_mz": denominator if sign > 0 else numerator,
                    "median_log2_ratio_1": block["1"].median() * sign,
                    "median_log2_ratio_2": block["2"].median() * sign,
                    "log2_effect_1": signed_effect["1"],
                    "log2_effect_2": signed_effect["2"],
                    "log2_patient_gap": gap,
                    "min_joint_detection": min(fractions),
                    "margin": margin,
                })
    columns = [
        "cell_type", "numerator_mz", "denominator_mz", "median_log2_ratio_1",
        "median_log2_ratio_2", "log2_effect_1", "log2_effect_2", "log2_patient_gap",
        "min_joint_detection", "margin",
    ]
    return pd.DataFrame(records, columns=columns).sort_values(
        ["cell_type", "margin"], ascending=[True, False], ignore_index=True
    )


def neighbor_enrichment(coordinates: pd.DataFrame, labels: pd.DataFrame, k: int = 15) -> pd.DataFrame:
    """Average same-patient neighbors among purified cells of the same type."""
    pure = labels.loc[labels["cell_type"] != "PBMC"]
    rows = []
    for kind, group in pure.groupby("cell_type"):
        points = coordinates.loc[group.index]
        model = NearestNeighbors(n_neighbors=min(k, len(points) - 1)).fit(points)
        neighbors = model.kneighbors(return_distance=False)
        patient = group["patient"].to_numpy()
        same = (patient[neighbors] == patient[:, None]).mean(axis=1)
        observed = pd.Series(same, index=group.index).groupby(level="file").mean().mean()
        counts = group["patient"].value_counts()
        expected = ((counts - 1) / (len(group) - 1)).mean()
        rows.append({"cell_type": kind, "same_patient": observed, "random_baseline": expected})
    return pd.DataFrame(rows)


def transfer_labels(expr: pd.DataFrame, labels: pd.DataFrame, method: str) -> pd.DataFrame:
    """Train on one patient's purified samples and score all cells in the other.

    In each fold the panel is fixed by the export. Scaling, classifier and
    the class-specific reference radius use only the training patient's cells.
    """
    if method == "gmean":
        features = expr
    elif method == "sqrt_share":
        features = np.sqrt(relative_abundance(expr))
    elif method == "clr":
        features = _clr(relative_abundance(expr))
    else:
        raise ValueError("method must be gmean, sqrt_share, or clr.")
    results = []
    for patient in ("1", "2"):
        train = (labels["patient"] != patient) & (labels["cell_type"] != "PBMC")
        test = labels["patient"] == patient
        train_kind = labels.loc[train, "cell_type"].to_numpy()
        x_train = features.loc[train].to_numpy()
        x_test = features.loc[test].to_numpy()
        if method == "gmean":
            scaler = StandardScaler().fit(x_train)
            x_train = scaler.transform(x_train).clip(-10, 10)
            x_test = scaler.transform(x_test).clip(-10, 10)
        model = LogisticRegression(C=1, class_weight="balanced", max_iter=2000)
        model.fit(x_train, train_kind)
        candidates = model.predict(x_test)
        supported = np.zeros(len(x_test), dtype=bool)
        for kind in model.classes_:
            reference = x_train[train_kind == kind]
            center = reference.mean(axis=0)
            radius = np.quantile(np.linalg.norm(reference - center, axis=1), 0.95)
            chosen = candidates == kind
            supported[chosen] = np.linalg.norm(x_test[chosen] - center, axis=1) <= radius
        results.append(labels.loc[test].assign(
            method=method,
            predicted=candidates,
            within_reference_radius=supported,
        ))
    return pd.concat(results)


def analyze_xkx(output_dir: str | Path, include_umap: bool = False) -> dict[str, pd.DataFrame]:
    """Run the export-based analysis. UMAP is optional and used only for diagnosis."""
    from scMAP.method.pca import run_pca
    from scMAP.method.scale import scale_matrix

    expr, labels = load_xkx_export(output_dir)
    tic, tic_labels = load_xkx_export(output_dir, norm="tic")
    anchor, anchor_labels = load_xkx_export(output_dir, norm="anchor")
    if not (labels.equals(tic_labels) and labels.equals(anchor_labels)
            and expr.columns.equals(tic.columns) and expr.columns.equals(anchor.columns)):
        raise ValueError("The normalization exports do not have identical cell and m/z indexes.")
    shares = relative_abundance(expr)
    tic_shares = relative_abundance(tic)
    qc = labels.assign(
        detected_peaks=expr.gt(0).sum(axis=1),
        anchor_over_tic=tic[760.5851],
        panel_over_tic=tic.sum(axis=1),
    ).groupby(["cell_type", "patient"]).agg(
        cells=("detected_peaks", "size"),
        median_detected_peaks=("detected_peaks", "median"),
        median_anchor_over_tic=("anchor_over_tic", "median"),
        median_panel_over_tic=("panel_over_tic", "median"),
    ).reset_index()
    qc["max_gmean_anchor_difference"] = np.abs(expr.to_numpy() - anchor.to_numpy()).max()
    qc["max_gmean_tic_share_difference"] = np.abs(shares.to_numpy() - tic_shares.to_numpy()).max()
    profiles, distances, matches = sample_profiles(expr, labels)
    pca = run_pca(scale_matrix(expr, clip_value=10.0), n_components=10, center=False, scale=False)
    scores = pca["cell_embeddings"]
    # Use the file order and preprocessing of scMAP_group_marker_xkx.ipynb.
    spaces = {"gmean_PCA10": scores, "sqrt_share": np.sqrt(shares)}
    if include_umap:
        from scMAP.group_marker import embed_subset_umap

        spaces["gmean_UMAP2"] = embed_subset_umap(scores, n_neighbors=5, min_dist=0.0)
    neighbors = pd.concat(
        [neighbor_enrichment(space, labels).assign(space=name) for name, space in spaces.items()],
        ignore_index=True,
    )
    transfers = pd.concat([transfer_labels(expr, labels, method)
                           for method in ("gmean", "sqrt_share", "clr")])
    pure = transfers[transfers["cell_type"] != "PBMC"].copy()
    pure["correct"] = pure["cell_type"].eq(pure["predicted"])
    scores = pure.groupby(["method", "patient", "cell_type"]).agg(
        cells=("correct", "size"), recall=("correct", "mean"),
        reference_support=("within_reference_radius", "mean"),
    ).reset_index()
    confusion = pure.groupby(["method", "patient", "cell_type", "predicted"]).size().rename("cells").reset_index()
    # Score the same held-out predictions after combining CD4 and CD8 as T.
    coarse = pure.assign(
        cell_type=pure["cell_type"].replace({"CD4": "T", "CD8": "T"}),
        predicted=pure["predicted"].replace({"CD4": "T", "CD8": "T"}),
    )
    coarse["correct"] = coarse["cell_type"].eq(coarse["predicted"])
    coarse_scores = coarse.groupby(["method", "patient", "cell_type"]).agg(
        cells=("correct", "size"), recall=("correct", "mean"),
    ).reset_index()
    pbmc = transfers[transfers["cell_type"] == "PBMC"].copy()
    pbmc["assignment"] = pbmc["predicted"].where(pbmc["within_reference_radius"], "Outside reference")
    pbmc = pbmc.groupby(["method", "patient", "assignment"]).size().rename("cells").reset_index()
    pbmc["fraction"] = pbmc["cells"] / pbmc.groupby(["method", "patient"])["cells"].transform("sum")
    return {
        "sample_qc": qc,
        "sample_profiles": profiles,
        "sample_distances": distances,
        "cross_patient_matches": matches,
        "neighbor_enrichment": neighbors,
        "transfer_scores": scores,
        "transfer_coarse_scores": coarse_scores,
        "transfer_confusion": confusion,
        "pbmc_reference": pbmc,
        "candidate_ratios": reproducible_ratios(expr, labels),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="scMAP_test.ipynb output directory")
    parser.add_argument("--include-umap", action="store_true", help="Diagnose the current UMAP")
    args = parser.parse_args()
    tables = analyze_xkx(args.output_dir, include_umap=args.include_umap)
    destination = args.output_dir / "donor_analysis"
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(destination / f"{name}.csv", index=name in {"sample_profiles", "sample_distances"})
    print(f"Wrote {len(tables)} tables to {destination}")
