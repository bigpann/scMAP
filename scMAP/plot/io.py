"""Load matrices saved by ``scMAP_test`` / ``scMAP_main`` for downstream plots.

All loaders return DataFrames whose column labels are ``float`` m/z values, so
that downstream code can refer to a feature either by float (``760.5885``) or
by string lookup through pandas (``df[760.5885]``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import pandas as pd

__all__ = [
    "MetaboData",
    "infer_norm_tag_from_path",
    "resolve_norm_dir",
    "list_per_file_norm_names",
    "load_global_metabolites",
    "load_merged_norm",
    "load_merged_scaled",
    "load_per_file_norm",
    "load_per_file_norm_dir",
    "load_selected_per_file_norm",
]


_NORM_TAGS = ("tic", "anchor", "gmean", "sum")
_NORM_DIRNAMES = {tag: f"aligned_mat_norm_{tag}" for tag in _NORM_TAGS}
_SCALED_FILENAMES = {tag: f"merged_scaled_{tag}.csv" for tag in _NORM_TAGS}
_PER_FILE_SUFFIX = {tag: f"_aligned_metabolite_mat_norm_{tag}.csv" for tag in _NORM_TAGS}


def infer_norm_tag_from_path(path: str | Path) -> str:
    """Infer the normalization mode from a directory name or path segment."""
    name = Path(path).name.lower()
    if name in _NORM_TAGS:
        return name
    for tag in _NORM_TAGS:
        if tag in name:
            return tag
    raise ValueError(
        f"Cannot infer norm type from path {path!r}; "
        "expected directory name 'tic', 'anchor', 'gmean', or 'sum'."
    )


def resolve_norm_dir(path: str | Path, *, norm: str | None = None) -> Path:
    """Resolve a per-file normalized-matrix directory from scMAP_test outputs.

    Accepts either:
    - the tic/anchor/gmean/sum folder itself, e.g. ``output/normalized_only/gmean``
    - scMAP_test ``output_dir``, e.g. ``output`` (then uses ``normalized_only/<norm>``)
    - scMAP_main layout ``output/aligned_mat_norm_<norm>``
    """
    path = Path(path)
    name = path.name.lower()
    if name in _NORM_TAGS:
        if norm is not None and norm != name:
            raise ValueError(f"Directory is {name!r} but norm={norm!r}.")
        if not path.is_dir():
            raise FileNotFoundError(f"Expected directory at {path}.")
        return path

    if norm is None:
        raise ValueError(
            f"Path {path} is not a tic/anchor/gmean/sum directory; "
            "pass norm='tic', 'anchor', 'gmean', or 'sum'."
        )
    if norm not in _PER_FILE_SUFFIX:
        raise ValueError(f"norm must be one of {sorted(_PER_FILE_SUFFIX)}; got {norm!r}")

    candidates = [
        path / "normalized_only" / norm,
        path / _NORM_DIRNAMES[norm],
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"No per-file {norm} matrices under {path}. "
        f"Looked for: {candidates}. "
        "Point to scMAP_test.ipynb output_dir or to normalized_only/tic|anchor|gmean|sum."
    )


def list_per_file_norm_names(
    norm_dir: str | Path,
    *,
    norm: str | None = None,
) -> list[str]:
    """List file stems available as per-file normalized matrices."""
    resolved = resolve_norm_dir(norm_dir, norm=norm)
    tag = infer_norm_tag_from_path(resolved)
    suffix = _PER_FILE_SUFFIX[tag]
    names = [csv_path.name[: -len(suffix)] for csv_path in sorted(resolved.glob(f"*{suffix}"))]
    if not names:
        raise FileNotFoundError(
            f"No CSVs matching *{suffix} were found inside {resolved}"
        )
    return names


def _columns_to_float(df: pd.DataFrame) -> pd.DataFrame:
    """Cast metabolite (column) labels to ``float`` when possible.

    Per-file matrices store m/z as the column header. We keep the float
    semantics so users can pass ``features=[760.5885]`` directly.
    """
    try:
        df.columns = [float(c) for c in df.columns]
    except (TypeError, ValueError):
        pass
    return df


def _load_per_file_csvs(directory: Path, suffix: str) -> dict[str, pd.DataFrame]:
    """Load ``*<suffix>`` CSVs from a flat directory."""
    result: dict[str, pd.DataFrame] = {}
    for csv_path in sorted(directory.glob(f"*{suffix}")):
        file_name = csv_path.name[: -len(suffix)]
        df = pd.read_csv(csv_path, index_col=0)
        if suffix == _PER_FILE_SUFFIX["sum"]:
            # A blank row has an undefined denominator and cannot contribute to plots.
            df = df.dropna(how="all")
        df.index.name = "Cell"
        result[file_name] = _columns_to_float(df)
    if not result:
        raise FileNotFoundError(
            f"No CSVs matching *{suffix} were found inside {directory}"
        )
    return result


def load_per_file_norm_dir(norm_dir: str | Path, *, norm: str | None = None) -> dict[str, pd.DataFrame]:
    """Load per-file normalized matrices from a flat directory.

    ``norm_dir`` may be ``output/normalized_only/tic|anchor|gmean|sum``, or the parent
    ``output`` directory from ``scMAP_test.ipynb`` (then pass ``norm``).
    """
    resolved = resolve_norm_dir(norm_dir, norm=norm)
    tag = infer_norm_tag_from_path(resolved)
    return _load_per_file_csvs(resolved, _PER_FILE_SUFFIX[tag])


def load_selected_per_file_norm(
    norm_dir: str | Path,
    file_names: Iterable[str],
    *,
    norm: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Load a subset of per-file norm matrices by file name."""
    all_files = load_per_file_norm_dir(norm_dir, norm=norm)

    selected: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for file_name in file_names:
        if file_name in all_files:
            selected[file_name] = all_files[file_name]
        else:
            missing.append(file_name)
    if missing:
        raise ValueError(
            f"File(s) not found under {norm_dir}: {missing}. "
            f"Available: {sorted(all_files)}"
        )
    return selected


def load_per_file_norm(output_dir: str | Path, norm: str = "tic") -> dict[str, pd.DataFrame]:
    """Load per-file normalized matrices saved as
    ``output_dir/aligned_mat_norm_<norm>/<File>_aligned_metabolite_mat_norm_<norm>.csv``.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping ``file_name -> cell x metabolite`` DataFrame (index is ``Cell``).
    """
    if norm not in _NORM_DIRNAMES:
        raise ValueError(f"norm must be one of {sorted(_NORM_DIRNAMES)}; got {norm!r}")

    sub_dir = Path(output_dir) / _NORM_DIRNAMES[norm]
    if not sub_dir.is_dir():
        raise FileNotFoundError(
            f"Expected per-file norm directory at {sub_dir}. "
            "Did you run scMAP_main.ipynb cell 12 with the same output_dir?"
        )

    return _load_per_file_csvs(sub_dir, _PER_FILE_SUFFIX[norm])


def load_merged_norm(
    per_file: dict[str, pd.DataFrame] | None = None,
    output_dir: str | Path | None = None,
    norm: str = "tic",
) -> pd.DataFrame:
    """Concatenate per-file norm matrices into a single ``MultiIndex(File, Cell) x metabolite`` table.

    Provide either ``per_file`` (preferred when already loaded) or ``output_dir``.
    Cells whose metabolite column is missing in some files are filled with 0.
    """
    if per_file is None:
        if output_dir is None:
            raise ValueError("Provide either `per_file` or `output_dir`.")
        per_file = load_per_file_norm(output_dir, norm=norm)

    if not per_file:
        raise ValueError("Empty per-file dictionary; nothing to merge.")

    frames = []
    for file_name, df in per_file.items():
        keyed = df.copy()
        keyed = keyed.assign(File=file_name).set_index("File", append=True)
        keyed = keyed.reorder_levels(["File", keyed.index.names[0]])
        frames.append(keyed)

    merged = pd.concat(frames, axis=0).fillna(0.0)
    merged.index.set_names(["File", "Cell"], inplace=True)
    return _columns_to_float(merged)


def load_merged_scaled(output_dir: str | Path, norm: str = "tic") -> pd.DataFrame:
    """Load the merged auto-scaled matrix from ``output_dir/merged_full/merged_scaled_<norm>.csv``.

    Returns a DataFrame with a ``MultiIndex(File, Cell)`` row index.
    """
    if norm not in _SCALED_FILENAMES:
        raise ValueError(f"norm must be one of {sorted(_SCALED_FILENAMES)}; got {norm!r}")

    csv_path = Path(output_dir) / "merged_full" / _SCALED_FILENAMES[norm]
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Expected merged scaled matrix at {csv_path}. "
            "Did you run scMAP_main.ipynb cell 12 with the same output_dir?"
        )

    df = pd.read_csv(csv_path, index_col=[0, 1])
    df.index.set_names(["File", "Cell"], inplace=True)
    return _columns_to_float(df)


def load_global_metabolites(output_dir: str | Path) -> pd.DataFrame:
    """Load ``output_dir/global/global_metabolites.csv``.

    Columns are typically ``[GlobalMetaboliteID, GlobalMz, FileOccurrence]``.
    """
    csv_path = Path(output_dir) / "global" / "global_metabolites.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Expected global metabolites table at {csv_path}.")
    return pd.read_csv(csv_path)


@dataclass
class MetaboData:
    """In-memory container for the matrices used by downstream plots."""

    output_dir: Path
    norm: str
    group_map: dict[str, str]
    per_file_norm: dict[str, pd.DataFrame]
    norm_matrix: pd.DataFrame
    scaled_matrix: pd.DataFrame
    global_metabolites: pd.DataFrame = field(default_factory=pd.DataFrame)

    @classmethod
    def from_output_dir(
        cls,
        output_dir: str | Path,
        group_map: dict[str, str],
        norm: str = "tic",
    ) -> "MetaboData":
        output_dir = Path(output_dir)
        per_file = load_per_file_norm(output_dir, norm=norm)

        unknown_files = sorted(set(group_map) - set(per_file))
        if unknown_files:
            raise ValueError(
                "group_map references files that are not present under "
                f"{output_dir / _NORM_DIRNAMES[norm]}: {unknown_files}. "
                f"Available: {sorted(per_file)}"
            )
        # Restrict per_file to files referenced in group_map (preserves group_map ordering semantics).
        per_file = {fn: per_file[fn] for fn in group_map}

        norm_matrix = load_merged_norm(per_file=per_file)
        scaled_matrix = load_merged_scaled(output_dir, norm=norm)

        try:
            globals_df = load_global_metabolites(output_dir)
        except FileNotFoundError:
            globals_df = pd.DataFrame()

        return cls(
            output_dir=output_dir,
            norm=norm,
            group_map=dict(group_map),
            per_file_norm=per_file,
            norm_matrix=norm_matrix,
            scaled_matrix=scaled_matrix,
            global_metabolites=globals_df,
        )

    def available_groups(self) -> list[str]:
        return sorted(set(self.group_map.values()))

    def files_in_group(self, group: str) -> list[str]:
        return [f for f, g in self.group_map.items() if g == group]

    def cell_groups(self, matrix: pd.DataFrame | None = None) -> pd.Series:
        """Return a Series of group labels aligned with ``matrix.index`` (defaults to norm_matrix)."""
        if matrix is None:
            matrix = self.norm_matrix
        files = matrix.index.get_level_values("File")
        return pd.Series(files.map(self.group_map), index=matrix.index, name="group")

    def slice_groups(
        self,
        matrix: pd.DataFrame,
        groups: Iterable[str],
    ) -> dict[str, pd.DataFrame]:
        """Return ``{group: sub_df}`` for the requested groups (rows of ``matrix``)."""
        files_by_group = {g: set(self.files_in_group(g)) for g in groups}
        out: dict[str, pd.DataFrame] = {}
        files_index = matrix.index.get_level_values("File")
        for g, files in files_by_group.items():
            mask = files_index.isin(files)
            sub = matrix.loc[mask]
            if sub.empty:
                raise ValueError(f"No cells found for group {g!r}.")
            out[g] = sub
        return out
