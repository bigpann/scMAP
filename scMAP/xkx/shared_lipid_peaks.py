"""Find and visualize individual m/z features shared across xkx patients."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from scMAP.xkx.donor_profiles import relative_abundance
from scMAP.xkx.report_plots import PATIENT_COLORS, TYPE_ORDER


def peak_annotations(reference_csv: str | Path) -> pd.DataFrame:
    """Attach all listed annotations at each exact theoretical m/z."""
    reference = pd.read_csv(reference_csv)
    mz = "Theoretical mass, m/z"
    reference[mz] = pd.to_numeric(reference[mz], errors="coerce").round(4)
    columns = {"Metabolites assignment": "putative_lipid", "Formula": "listed_ion"}
    return reference.dropna(subset=[mz]).groupby(mz)[list(columns)].agg(
        lambda values: " | ".join(dict.fromkeys(str(v) for v in values.dropna()))
    ).rename(columns=columns).rename_axis("mz").reset_index()


def _balanced_auc(target: pd.DataFrame, references: list[pd.DataFrame]) -> np.ndarray:
    """Average the target-vs-reference AUC across types, with half credit for ties."""
    scores = [
        mannwhitneyu(target, other, axis=0, method="asymptotic").statistic
        / (len(target) * len(other))
        for other in references
    ]
    return np.mean(scores, axis=0)


def shared_lipid_peaks(
    tic: pd.DataFrame,
    labels: pd.DataFrame,
    reference_csv: str | Path,
    min_detection: float = 0.70,
    min_auc: float = 0.60,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return reproducibly detected individual peaks, enriched candidates and sample scores.

    Enrichment requires AUC above the threshold in both patients, using TIC
    normalization and the single peak's share of the measured panel as a
    sensitivity check. Non-target types contribute equally. The combined T
    target requires separate passes in CD4 and CD8 against non-T references.
    """
    if not 0 < min_detection <= 1 or not 0.5 < min_auc <= 1:
        raise ValueError("Use a detection threshold in (0, 1] and an AUC threshold in (0.5, 1].")
    if not tic.index.equals(labels.index):
        raise ValueError("Peak matrix and sample labels must have identical cell indexes.")
    samples = {name: mat for name, mat in tic.groupby(level="file", sort=False)}
    shares = {name: relative_abundance(mat) for name, mat in samples.items()}
    by_file = labels.groupby(level="file").first()
    kinds = by_file["cell_type"].unique()
    targets = {kind: [kind] for kind in kinds}
    if {"CD4", "CD8"} <= targets.keys() and "T" not in targets:
        targets["T"] = ["CD4", "CD8"]

    frames = []
    for target, members in targets.items():
        for name, row in by_file.loc[by_file["cell_type"].isin(members)].iterrows():
            kind, patient = row[["cell_type", "patient"]]
            raw = samples[name]
            comparison = (
                by_file["patient"].eq(patient)
                & ~by_file["cell_type"].isin([*members, "PBMC"])
            )
            refs = by_file.index[comparison]
            auc_tic, auc_panel = (np.nan, np.nan)
            if target != "PBMC" and len(refs):
                auc_tic = _balanced_auc(raw, [samples[ref] for ref in refs])
                auc_panel = _balanced_auc(shares[name], [shares[ref] for ref in refs])
            frames.append(pd.DataFrame({
                "target": target, "file": name, "cell_type": kind, "patient": patient,
                "mz": raw.columns, "n_cells": len(raw),
                "detection": raw.gt(0).mean().to_numpy(),
                "median_tic_normalized_intensity": raw.median().to_numpy(),
                "auc_tic": auc_tic, "auc_panel_share": auc_panel,
            }))
    annotations = peak_annotations(reference_csv)
    detail = pd.concat(frames, ignore_index=True).merge(annotations, on="mz", how="left", validate="many_to_one")
    stats = detail.groupby(["target", "mz", "patient"]).agg(
        detection=("detection", "min"), auc_tic=("auc_tic", "min"), auc_panel_share=("auc_panel_share", "min"),
    ).unstack("patient")
    stats.columns = [f"{metric}_{patient}" for metric, patient in stats.columns]
    stats = stats.reset_index().merge(annotations, on="mz", how="left", validate="many_to_one")
    stats["min_detection"] = stats[["detection_1", "detection_2"]].min(axis=1)
    stats["min_auc"] = stats[["auc_tic_1", "auc_tic_2", "auc_panel_share_1", "auc_panel_share_2"]].min(
        axis=1, skipna=False
    )
    detected = stats.loc[stats["min_detection"].ge(min_detection)].sort_values(
        ["target", "min_detection", "mz"], ascending=[True, False, True], ignore_index=True,
    )
    enriched = detected.loc[detected["min_auc"].ge(min_auc)].sort_values(
        ["target", "min_auc", "min_detection", "mz"], ascending=[True, False, False, True], ignore_index=True,
    )
    return detected, enriched, detail


def plot_shared_peaks(detected: pd.DataFrame, enriched: pd.DataFrame, min_auc: float, top_per_type: int = 2):
    """Show how many peaks are shared and compare the best single-peak effects."""
    types = [kind for kind in TYPE_ORDER if kind in set(detected["target"])]
    fig, (counts_ax, effects_ax) = plt.subplots(
        1, 2, figsize=(12, max(4.1, 2.5 + 0.34 * top_per_type * len(types))),
        width_ratios=[1, 1.7], layout="constrained",
    )
    numbers = detected.groupby("target").size().reindex(types, fill_value=0)
    selected = enriched.groupby("target").size().reindex(types, fill_value=0)
    y = np.arange(len(types))
    counts_ax.barh(y, numbers, color="#b8cbd2", label="Shared detection")
    counts_ax.barh(y, selected, color="#216985", label="Also enriched")
    for i, (hits, total) in enumerate(zip(selected, numbers, strict=True)):
        counts_ax.text(total + 0.4, i, f"{hits}/{total}" if types[i] != "PBMC" else str(total),
                       va="center", fontsize=9)
    counts_ax.set(yticks=y, yticklabels=types, xlim=(0, max(numbers.max() * 1.24, 1)),
                  xlabel="Individual m/z features", title="A  Shared peaks and enrichment")
    counts_ax.invert_yaxis()
    counts_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)

    picks = pd.concat([enriched.loc[enriched["target"].eq(kind)].head(top_per_type) for kind in types])
    for i, row in enumerate(picks.itertuples()):
        points = [row.auc_tic_1, row.auc_tic_2]
        effects_ax.plot(points, [i, i], color="#a7b5bc", zorder=1)
        effects_ax.scatter(points, [i, i], c=PATIENT_COLORS, s=38, zorder=2)
    labels = [f"{row.target}   {row.mz:.4f}" for row in picks.itertuples()]
    effects_ax.axvline(min_auc, color="#718187", ls="--", lw=1)
    effects_ax.set(yticks=range(len(labels)), yticklabels=labels, xlim=(0.49, 1.01),
                   xlabel="Within-patient AUC (TIC-normalized peak intensity)",
                   title="B  Top reproducibly enriched peaks")
    effects_ax.invert_yaxis()
    if picks.empty:
        effects_ax.text(0.5, 0.5, "No peaks passed enrichment thresholds", ha="center", transform=effects_ax.transAxes)
    else:
        effects_ax.legend(
            handles=[Line2D([], [], marker="o", linestyle="", color=c, label=f"Patient {p}")
                     for p, c in zip(("1", "2"), PATIENT_COLORS, strict=True)],
            loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8,
        )
    fig.suptitle("Shared lipid signals across patients")
    return fig


def plot_peak_distribution(tic: pd.DataFrame, labels: pd.DataFrame, mz: float, annotation: str = ""):
    """Show one peak's TIC-normalized abundance and detection across the samples."""
    kinds = [kind for kind in TYPE_ORDER if kind in set(labels["cell_type"])]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7), sharey=True, layout="constrained")
    for patient, color, ax in zip(("1", "2"), PATIENT_COLORS, axes, strict=True):
        values = [tic.loc[f"{kind}_{patient}", mz] for kind in kinds]
        positive = [v[v.gt(0)].to_numpy() * 100 for v in values]
        boxes = ax.boxplot(
            positive, widths=0.56, patch_artist=True, showfliers=False, manage_ticks=False,
            medianprops={"color": "white", "linewidth": 1.5},
        )
        for x, (box, sample) in enumerate(zip(boxes["boxes"], values, strict=True), start=1):
            box.set(facecolor=color, edgecolor=color)
            ax.text(x, 0.02, f"{sample.gt(0).mean():.0%}", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8, color=color)
        ax.set(yscale="log", xticks=np.arange(1, len(kinds) + 1), xlim=(0.5, len(kinds) + 0.5),
               title=f"Patient {patient}")
        ax.set_xticklabels(kinds, rotation=32, ha="right")
        ax.grid(axis="y", which="major", color="#dfe7eb", linewidth=0.7)
        ax.set_axisbelow(True)
    lower, upper = axes[0].get_ylim()
    axes[0].set(ylim=(lower / 1.8, upper), ylabel="Peak intensity / TIC (%) · log scale")
    title = f"Single lipid signal · m/z {mz:.4f}"
    if annotation:
        title += f" · {annotation}"
    fig.suptitle(title, fontsize=12)
    fig.supxlabel("Detection rates are labeled below the boxplots of detected cells", fontsize=9)
    return fig
