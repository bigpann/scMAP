"""Descriptive single-peak comparisons for two xkx patient samples per type."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scMAP.xkx.donor_profiles import relative_abundance
from scMAP.xkx.shared_lipid_peaks import peak_annotations


def _log2_change(target: pd.Series, reference: pd.Series) -> pd.Series:
    # Keep a positive signal compared with a zero reference distinct from a finite fold.
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log2(target / reference)


def compare_individual_peaks(
    tic: pd.DataFrame,
    labels: pd.DataFrame,
    reference_csv: str | Path,
    *,
    min_detection: float = 0.70,
    min_enrichment: float = 0.25,
    min_patient_shift: float = 0.50,
) -> dict[str, pd.DataFrame]:
    """Summarize detection and medians per file, then compare these descriptive values.

    Sample medians include zeros. Non-target reference types have equal weight
    within each patient. T candidates must pass for both CD4 and CD8.
    Between-patient shifts refer to differences in the measured-panel share.
    No cell-level hypothesis tests or models are used.
    """
    if not 0.5 < min_detection <= 1 or min_enrichment <= 0 or min_patient_shift <= 0:
        raise ValueError("Use detection > 50% and positive log2-change thresholds.")
    if not tic.index.equals(labels.index):
        raise ValueError("The cell labels must match the intensity table.")
    file_labels = labels.groupby(level="file").first()
    tic_medians = tic.groupby(level="file").median()
    panel_medians = relative_abundance(tic).groupby(level="file").median()
    detection = tic.gt(0).groupby(level="file").mean()
    annotations = peak_annotations(reference_csv)

    intensity = []
    enrichment = []
    shifts = []
    types = file_labels["cell_type"].unique()
    targets = {kind: [kind] for kind in types}
    if "T" not in targets and {"CD4", "CD8"}.issubset(targets):
        targets["T"] = ["CD4", "CD8"]
    for name, row in file_labels.iterrows():
        intensity.append(pd.DataFrame({
            "file": name, "cell_type": row["cell_type"], "patient": row["patient"],
            "mz": tic.columns, "cells": len(tic.loc[name]),
            "detection": detection.loc[name].to_numpy(),
            "median_tic": tic_medians.loc[name].to_numpy(),
            "median_panel_share": panel_medians.loc[name].to_numpy(),
        }))
    for kind in types:
        first, second = f"{kind}_1", f"{kind}_2"
        shifts.append(pd.DataFrame({
            "cell_type": kind, "mz": tic.columns,
            "detection_1": detection.loc[first].to_numpy(),
            "detection_2": detection.loc[second].to_numpy(),
            "median_panel_share_1": panel_medians.loc[first].to_numpy(),
            "median_panel_share_2": panel_medians.loc[second].to_numpy(),
            "log2_change_panel": _log2_change(panel_medians.loc[second], panel_medians.loc[first]).to_numpy(),
            "log2_change_tic": _log2_change(tic_medians.loc[second], tic_medians.loc[first]).to_numpy(),
        }))
    for target, members in targets.items():
        for name, row in file_labels.loc[file_labels["cell_type"].isin(members)].iterrows():
            patient = row["patient"]
            refs = file_labels.index[
                file_labels["patient"].eq(patient) & ~file_labels["cell_type"].isin([*members, "PBMC"])
            ]
            tic_change = panel_change = np.full(len(tic.columns), np.nan)
            if target != "PBMC" and len(refs):
                tic_change = _log2_change(tic_medians.loc[name], tic_medians.loc[refs].median()).to_numpy()
                panel_change = _log2_change(
                    panel_medians.loc[name], panel_medians.loc[refs].median(),
                ).to_numpy()
            enrichment.append(pd.DataFrame({
                "target": target, "file": name, "patient": patient, "mz": tic.columns,
                "detection": detection.loc[name].to_numpy(),
                "log2_enrichment_tic": tic_change,
                "log2_enrichment_panel": panel_change,
            }))

    def annotated(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.merge(annotations, on="mz", how="left", validate="many_to_one")

    detail = pd.concat(enrichment, ignore_index=True)
    summary = detail.groupby(["target", "mz", "patient"])[
        ["detection", "log2_enrichment_tic", "log2_enrichment_panel"]
    ].min().unstack("patient")
    summary.columns = [f"{metric}_{patient}" for metric, patient in summary.columns]
    summary = annotated(summary.reset_index())
    summary["min_detection"] = summary[["detection_1", "detection_2"]].min(axis=1)
    effects = [column for column in summary if column.startswith("log2_enrichment_")]
    summary["min_log2_enrichment"] = summary[effects].min(axis=1, skipna=False)
    shared = summary.loc[summary["min_detection"].ge(min_detection)].sort_values(
        ["target", "min_detection", "mz"], ascending=[True, False, True], ignore_index=True,
    )
    candidates = shared.loc[shared["min_log2_enrichment"].ge(min_enrichment)].sort_values(
        ["target", "min_log2_enrichment", "min_detection", "mz"],
        ascending=[True, False, False, True], ignore_index=True,
    )
    differences = annotated(pd.concat(shifts, ignore_index=True))
    differences["min_detection"] = differences[["detection_1", "detection_2"]].min(axis=1)
    differences["abs_log2_change_panel"] = differences["log2_change_panel"].abs()
    both_detected = differences["min_detection"].ge(min_detection)
    differences["reported_shift"] = (
        both_detected & differences["abs_log2_change_panel"].ge(min_patient_shift)
    )
    differences = differences.sort_values(
        ["cell_type", "abs_log2_change_panel", "mz"],
        ascending=[True, False, True], ignore_index=True,
    )
    return {
        "shared_lipid_peaks": shared,
        "type_enriched_peaks": candidates,
        "type_enrichment_by_sample": annotated(detail),
        "same_type_patient_shifts": differences,
        "peak_intensities_by_sample": annotated(pd.concat(intensity, ignore_index=True)),
    }
