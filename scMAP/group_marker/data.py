"""Load scMAP_test normalized CSVs and optional obs for group/cluster analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

from scMAP.plot.io import (
    infer_norm_tag_from_path,
    list_per_file_norm_names,
    load_merged_norm,
    load_per_file_norm_dir,
    resolve_norm_dir,
)

__all__ = ["AnalysisData", "available_norm_files", "load_analysis_data"]


def _default_cluster_col(obs: pd.DataFrame, norm: str) -> str:
    preferred = [
        f"cluster_harmony_{norm}",
        f"cluster_pca_{norm}",
        f"cluster_norm_{norm}",
        f"cluster_metabolites_{norm}",
    ]
    for col in preferred:
        if col in obs.columns:
            return col
    cluster_cols = [c for c in obs.columns if str(c).startswith("cluster_")]
    if not cluster_cols:
        raise ValueError(
            "No cluster_* columns in obs.csv. "
            "Re-run scMAP_test.ipynb after find_clusters() so obs.csv is exported."
        )
    return str(cluster_cols[0])


def _load_obs(obs_path: Path) -> pd.DataFrame:
    if not obs_path.is_file():
        raise FileNotFoundError(
            f"Missing {obs_path}. Run scMAP_test.ipynb through the export cell "
            "(it writes output_dir/obs.csv after clustering)."
        )
    obs = pd.read_csv(obs_path, index_col=[0, 1])
    if not isinstance(obs.index, pd.MultiIndex) or obs.index.nlevels < 2:
        raise ValueError(
            f"{obs_path} must have a 2-level index (File, Cell). "
            "Re-run scMAP_test.ipynb export."
        )
    obs.index = pd.MultiIndex.from_arrays(
        [
            obs.index.get_level_values(0).astype(str),
            obs.index.get_level_values(1).astype(str),
        ],
        names=["File", "Cell"],
    )
    return obs


@dataclass
class AnalysisData:
    """Merged normalized matrix plus per-cell group/cluster labels."""

    output_dir: Path
    norm: str
    expr: pd.DataFrame
    cell_group: pd.Series
    cluster: pd.Series
    obs: pd.DataFrame
    cluster_col: str
    group_col: str

    def available_groups(self) -> list[str]:
        return sorted(self.cell_group.dropna().astype(str).unique().tolist())

    def available_clusters(self) -> list[str]:
        vals = self.cluster.dropna().astype(str)
        vals = vals[~vals.isin({"nan", "None", ""})]
        return sorted(vals.unique().tolist(), key=_cluster_sort_key)

    def subset(self, groups: Sequence[str]) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
        """Return expression, group labels, and cluster labels for ``groups``."""
        wanted = [str(g) for g in groups]
        if not wanted:
            raise ValueError("groups must be a non-empty list of group names.")
        available = set(self.available_groups())
        missing = [g for g in wanted if g not in available]
        if missing:
            raise ValueError(
                f"Unknown group(s) {missing}. Available: {sorted(available)}"
            )
        mask = self.cell_group.astype(str).isin(wanted)
        expr = self.expr.loc[mask]
        labels = self.cell_group.loc[mask].astype(str)
        clusters = self.cluster.loc[mask].astype(str)
        if expr.empty:
            raise ValueError(f"No cells found for groups {wanted}.")
        empty = [g for g in wanted if int((labels == g).sum()) == 0]
        if empty:
            raise ValueError(f"No cells found for group(s) {empty}.")
        return expr, labels, clusters

    def subset_clusters(self, clusters: Sequence[str]) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
        """Return expression, group labels, and cluster labels for ``clusters``."""
        wanted = [str(c) for c in clusters]
        if not wanted:
            raise ValueError("clusters must be a non-empty list of cluster ids.")
        available = set(self.available_clusters())
        missing = [c for c in wanted if c not in available]
        if missing:
            raise ValueError(
                f"Unknown cluster(s) {missing}. Available: {sorted(available, key=_cluster_sort_key)}"
            )
        mask = self.cluster.astype(str).isin(wanted)
        expr = self.expr.loc[mask]
        labels = self.cell_group.loc[mask].astype(str)
        cluster_labels = self.cluster.loc[mask].astype(str)
        if expr.empty:
            raise ValueError(f"No cells found for clusters {wanted}.")
        empty = [c for c in wanted if int((cluster_labels == c).sum()) == 0]
        if empty:
            raise ValueError(f"No cells found for cluster(s) {empty}.")
        return expr, labels, cluster_labels


def _cluster_sort_key(cid: str) -> tuple:
    try:
        return (0, int(cid))
    except (TypeError, ValueError):
        return (1, str(cid))


def load_analysis_data(
    output_dir: str | Path,
    *,
    norm: str = "gmean",
    obs_path: str | Path | None = None,
    cluster_col: str | None = None,
    file_names: Iterable[str] | None = None,
    use_obs: bool = True,
) -> AnalysisData:
    """Load normalized_only CSVs written by scMAP_test.ipynb.

    Each input file is one group (``File`` in the merged index).
    Set ``use_obs=False`` for a matrix-only export and local clustering.
    """
    if not use_obs and (obs_path is not None or cluster_col is not None):
        raise ValueError("obs_path and cluster_col require use_obs=True.")
    output_dir = Path(output_dir)
    norm_dir = resolve_norm_dir(output_dir, norm=norm)
    tag = infer_norm_tag_from_path(norm_dir)
    per_file = load_per_file_norm_dir(norm_dir, norm=tag)

    if file_names is not None:
        file_names = [str(n) for n in file_names]
        missing = [n for n in file_names if n not in per_file]
        if missing:
            raise ValueError(
                f"File(s) not found under {norm_dir}: {missing}. "
                f"Available: {sorted(per_file)}"
            )
        per_file = {n: per_file[n] for n in file_names}

    expr = load_merged_norm(per_file=per_file)
    expr.index = pd.MultiIndex.from_arrays(
        [
            expr.index.get_level_values(0).astype(str),
            expr.index.get_level_values(1).astype(str),
        ],
        names=["File", "Cell"],
    )

    if use_obs:
        obs = _load_obs(Path(obs_path) if obs_path is not None else output_dir / "obs.csv")
        missing_cells = expr.index.difference(obs.index)
        if len(missing_cells) > 0:
            raise ValueError(
                f"{len(missing_cells)} cells in the normalized matrix are missing from obs.csv "
                f"(e.g. {list(missing_cells[:3])}). Re-run scMAP_test.ipynb export."
            )
        obs = obs.reindex(expr.index)
    else:
        obs = pd.DataFrame(index=expr.index)

    cluster_cols = [c for c in obs.columns if str(c).startswith("cluster_")]
    if cluster_col is not None:
        if cluster_col not in obs.columns:
            raise ValueError(
                f"obs column {cluster_col!r} not found. Available: {list(obs.columns)}"
            )
        resolved_cluster = str(cluster_col)
        cluster = obs[resolved_cluster].astype(str)
    elif cluster_cols:
        resolved_cluster = _default_cluster_col(obs, tag)
        cluster = obs[resolved_cluster].astype(str)
    else:
        resolved_cluster = ""
        cluster = pd.Series("", index=expr.index, dtype=str)

    files = expr.index.get_level_values("File").astype(str)
    cell_group = pd.Series(files.to_numpy(), index=expr.index, name="group")

    return AnalysisData(
        output_dir=output_dir,
        norm=tag,
        expr=expr,
        cell_group=cell_group,
        cluster=cluster,
        obs=obs,
        cluster_col=str(resolved_cluster),
        group_col="file",
    )


def available_norm_files(output_dir: str | Path, norm: str = "gmean") -> list[str]:
    return list_per_file_norm_names(output_dir, norm=norm)
