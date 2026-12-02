"""Audit absolute anchor and TIC intensities at exported xkx cell apices."""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

from scMAP.method.pipeline_utils import build_consensus_from_reference, load_reference_mz
from scMAP.xkx.donor_profiles import load_xkx_export


def audit_raw_scale(
    raw_dir: str | Path,
    reference_csv: str | Path,
    cells_per_file: int = 80,
) -> pd.DataFrame:
    """Sample cells evenly in export order and verify reconstructed anchor/TIC."""
    from scMAP.file.plugin import RawFileReader

    if cells_per_file < 1:
        raise ValueError("cells_per_file must be positive.")
    raw_dir = Path(raw_dir)
    tic, labels = load_xkx_export(raw_dir / "output", norm="tic")
    anchor_mz = 760.5851
    reference = load_reference_mz(reference_csv, anchor_mz)
    raw_paths = {path.stem: path for path in raw_dir.iterdir() if path.suffix.lower() == ".raw"}
    records = []
    for name, matrix in tic.groupby(level="file"):
        indices = np.linspace(0, len(matrix) - 1, min(len(matrix), cells_per_file), dtype=int)
        reader = RawFileReader(str(raw_paths[name].resolve()))
        try:
            for key, expected in matrix.iloc[indices][anchor_mz].items():
                match = re.fullmatch(r"Cell_\d+_scan_(\d+)(?:_(\d+))?", str(key[1]))
                if match is None:
                    raise ValueError(f"Could not retrieve scan span from {key}.")
                start = int(match[1])
                stop = int(match[2] or match[1])
                scans = pd.concat(
                    [reader.GetCentroidMassListFromScanNum(scan) for scan in range(start, stop + 1)]
                ).set_index("Scan")
                assigned, _ = build_consensus_from_reference(scans, reference, tol_da=0.03, ppm=20.0)
                xic = assigned.loc[assigned["ConsensusMz"].eq(anchor_mz), "Intensity"].groupby(level=0).sum()
                apex = xic.idxmax()
                raw_anchor = xic[apex]
                raw_tic = scans.loc[[apex], "Intensity"].sum()
                if not np.isclose(raw_anchor / raw_tic, expected, rtol=1e-6, atol=1e-12):
                    raise ValueError(f"RAW anchor/TIC differs from export for {key}.")
                kind, patient = labels.loc[key]
                records.append({
                    "file": name,
                    "cell": key[1],
                    "cell_type": kind,
                    "patient": patient,
                    "apex_scan": apex,
                    "raw_anchor": raw_anchor,
                    "raw_tic": raw_tic,
                })
        finally:
            reader.Close()
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("reference_csv", type=Path)
    parser.add_argument("--cells-per-file", type=int, default=80)
    args = parser.parse_args()
    observations = audit_raw_scale(args.raw_dir, args.reference_csv, args.cells_per_file)
    destination = args.raw_dir / "output" / "donor_analysis"
    destination.mkdir(parents=True, exist_ok=True)
    observations.to_csv(destination / "raw_apex_observations.csv", index=False)
    summary = observations.groupby(["cell_type", "patient"]).agg(
        sampled_cells=("raw_tic", "size"), median_raw_tic=("raw_tic", "median"),
        median_raw_anchor=("raw_anchor", "median"),
    )
    summary.to_csv(destination / "raw_apex_summary.csv")
    print(summary.to_string())
