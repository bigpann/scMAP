from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class PCAResult:
    cell_embeddings: pd.DataFrame = field(default_factory=pd.DataFrame)
    feature_loadings: pd.DataFrame = field(default_factory=pd.DataFrame)
    explained_variance: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    explained_variance_ratio: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))

    def clear(self) -> None:
        self.cell_embeddings = pd.DataFrame()
        self.feature_loadings = pd.DataFrame()
        self.explained_variance = np.array([], dtype=float)
        self.explained_variance_ratio = np.array([], dtype=float)

    def is_empty(self) -> bool:
        return (
            self.cell_embeddings.empty
            and self.feature_loadings.empty
            and self.explained_variance.size == 0
            and self.explained_variance_ratio.size == 0
        )

    def to_dict(self) -> dict[str, pd.DataFrame | np.ndarray]:
        return {
            'cell_embeddings': self.cell_embeddings.copy(),
            'feature_loadings': self.feature_loadings.copy(),
            'explained_variance': self.explained_variance.copy(),
            'explained_variance_ratio': self.explained_variance_ratio.copy(),
        }


@dataclass
class SCData:
    name: str
    raw: pd.DataFrame = field(default_factory=pd.DataFrame)
    offset: float = 0.0
    consensus: pd.DataFrame = field(default_factory=pd.DataFrame)
    mat: pd.DataFrame = field(default_factory=pd.DataFrame)
    consensus_mz: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    cell_events: pd.DataFrame = field(default_factory=pd.DataFrame)
    metabolite_screen: pd.DataFrame = field(default_factory=pd.DataFrame)
    metabolite_mat: pd.DataFrame = field(default_factory=pd.DataFrame)
    metabolite_mz: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    aligned_metabolite_map: pd.DataFrame = field(default_factory=pd.DataFrame)
    aligned_metabolite_mat: pd.DataFrame = field(default_factory=pd.DataFrame)
    aligned_metabolite_mat_norm_tic: pd.DataFrame = field(default_factory=pd.DataFrame)
    aligned_metabolite_mat_norm_anchor: pd.DataFrame = field(default_factory=pd.DataFrame)
    aligned_metabolite_mat_norm_gmean: pd.DataFrame = field(default_factory=pd.DataFrame)
    aligned_metabolite_mat_scaled_tic: pd.DataFrame = field(default_factory=pd.DataFrame)
    aligned_metabolite_mat_scaled_anchor: pd.DataFrame = field(default_factory=pd.DataFrame)
    aligned_metabolite_mat_scaled_gmean: pd.DataFrame = field(default_factory=pd.DataFrame)
    # UMAP (2D): PCA (umap_*); full scaled matrix (umap_*_metabolites); merged norm-only (umap_*_norm)
    umap_tic: pd.DataFrame = field(default_factory=pd.DataFrame)
    umap_anchor: pd.DataFrame = field(default_factory=pd.DataFrame)
    umap_gmean: pd.DataFrame = field(default_factory=pd.DataFrame)
    umap_tic_metabolites: pd.DataFrame = field(default_factory=pd.DataFrame)
    umap_anchor_metabolites: pd.DataFrame = field(default_factory=pd.DataFrame)
    umap_gmean_metabolites: pd.DataFrame = field(default_factory=pd.DataFrame)
    umap_tic_norm: pd.DataFrame = field(default_factory=pd.DataFrame)
    umap_anchor_norm: pd.DataFrame = field(default_factory=pd.DataFrame)
    umap_gmean_norm: pd.DataFrame = field(default_factory=pd.DataFrame)
    umap_tic_harmony: pd.DataFrame = field(default_factory=pd.DataFrame)
    umap_anchor_harmony: pd.DataFrame = field(default_factory=pd.DataFrame)
    umap_gmean_harmony: pd.DataFrame = field(default_factory=pd.DataFrame)

    def clear_norm_and_umap(self) -> None:
        for mode in ("tic", "anchor", "gmean"):
            setattr(self, f"aligned_metabolite_mat_norm_{mode}", pd.DataFrame())
            setattr(self, f"aligned_metabolite_mat_scaled_{mode}", pd.DataFrame())
            setattr(self, f"umap_{mode}", pd.DataFrame())
            setattr(self, f"umap_{mode}_metabolites", pd.DataFrame())
            setattr(self, f"umap_{mode}_norm", pd.DataFrame())
            setattr(self, f"umap_{mode}_harmony", pd.DataFrame())

    def _clear_results(self) -> None:
        self.consensus = pd.DataFrame()
        self.mat = pd.DataFrame()
        self.consensus_mz = np.array([], dtype=float)
        self.cell_events = pd.DataFrame()
        self.metabolite_screen = pd.DataFrame()
        self.metabolite_mat = pd.DataFrame()
        self.metabolite_mz = np.array([], dtype=float)
        self.aligned_metabolite_map = pd.DataFrame()
        self.aligned_metabolite_mat = pd.DataFrame()
        self.clear_norm_and_umap()

    def clear(self) -> None:
        self._clear_results()

    def set_offset(self, offset: float | None) -> None:
        if offset is None:
            return
        delta = float(offset) - self.offset
        self.offset = float(offset)
        if not self.raw.empty:
            self.raw['Mass'] = self.raw['Mass'] + delta
        self._clear_results()

    def cut(self, start: float | None, end: float | None) -> None:
        if start is None or end is None:
            return
        self.raw = self.raw.loc[start:end]
        self._clear_results()

    def exclude_mz_ranges(self, ranges: list[tuple[float, float]] | None) -> None:
        """Remove rows whose ``Mass`` falls inside any given m/z interval."""
        if not ranges or self.raw.empty:
            return
        if 'Mass' not in self.raw.columns:
            raise ValueError("raw must contain 'Mass' column for m/z exclusion")

        mass = self.raw['Mass'].astype(float)
        keep_mask = np.ones(len(self.raw), dtype=bool)
        for low, high in ranges:
            lo = float(low)
            hi = float(high)
            if lo > hi:
                lo, hi = hi, lo
            keep_mask &= ~mass.between(lo, hi, inclusive='both').to_numpy()

        self.raw = self.raw.loc[keep_mask]
        self._clear_results()

    def get_scan(self, scan: int, data_type: str = 'raw') -> pd.Series | pd.DataFrame:
        mapping = {
            'raw': self.raw,
            'consensus': self.consensus,
            'mat': self.mat,
        }
        if data_type not in mapping:
            raise ValueError("data_type must be 'raw', 'consensus', or 'mat'")
        return mapping[data_type].loc[scan]

    def reset(self) -> None:
        if self.offset != 0 and not self.raw.empty:
            self.raw['Mass'] = self.raw['Mass'] - self.offset
        self.offset = 0.0
        self._clear_results()
