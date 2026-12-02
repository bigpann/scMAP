"""基于筛后归一化矩阵的共性分析工具。

本模块只使用上游完成代谢物筛选后的每文件归一化矩阵
（``aligned_mat_norm_tic`` / ``aligned_mat_norm_anchor`` / ``aligned_mat_norm_gmean``）。
不使用 scaling / PCA / Harmony 等后续变换结果。
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Literal, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from .stats import bh_fdr

__all__ = [
    "build_file_feature_matrices",
    "compute_commonality",
    "rank_common_features",
    "plot_commonality_volcano",
    "plot_prevalence_scatter",
    "plot_commonality_heatmap",
    "plot_commonality_boxplot",
]

_TestKind = Literal["wilcoxon", "t"]


def _to_save_path(save: str | Path | None) -> Path | None:
    if save is None:
        return None
    p = Path(save)
    if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
        p = p.with_suffix(".svg")
    return p


def build_file_feature_matrices(
    per_file_norm: dict[str, pd.DataFrame],
    *,
    detection_threshold: float = 0.0,
    intensity_agg: str = "median",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """由归一化矩阵构建文件层面的检出率矩阵与强度矩阵。

    Parameters
    ----------
    per_file_norm
        ``file_name -> cell x feature`` 的归一化矩阵映射。
    detection_threshold
        细胞层面判阳阈值。满足 ``intensity > detection_threshold`` 记为阳性。
    intensity_agg
        每个文件内只在阳性细胞上做强度聚合：``median`` / ``mean``。

    Returns
    -------
    (prevalence_matrix, intensity_matrix)
        两个 ``file x feature`` 的 DataFrame，行列严格对齐。
    """
    if not per_file_norm:
        raise ValueError("per_file_norm is empty.")
    if intensity_agg not in {"median", "mean"}:
        raise ValueError("intensity_agg must be 'median' or 'mean'.")

    feature_union: list = sorted(set().union(*(df.columns for df in per_file_norm.values())))
    prevalence_rows: list[pd.Series] = []
    intensity_rows: list[pd.Series] = []

    for file_name, df in per_file_norm.items():
        aligned = df.reindex(columns=feature_union, fill_value=0.0).astype(float)
        positive = aligned > float(detection_threshold)

        prevalence = positive.mean(axis=0)
        prevalence.name = file_name

        masked = aligned.where(positive, np.nan)
        if intensity_agg == "median":
            intensity = masked.median(axis=0, skipna=True)
        else:
            intensity = masked.mean(axis=0, skipna=True)
        intensity = intensity.fillna(0.0)
        intensity.name = file_name

        prevalence_rows.append(prevalence)
        intensity_rows.append(intensity)

    prevalence_matrix = pd.DataFrame(prevalence_rows).astype(float)
    intensity_matrix = pd.DataFrame(intensity_rows).astype(float)
    prevalence_matrix.index.name = "File"
    intensity_matrix.index.name = "File"
    return prevalence_matrix, intensity_matrix


def _resolve_target_background_files(
    files: Sequence[str],
    target_files: Sequence[str],
    background_files: Sequence[str] | None,
) -> tuple[list[str], list[str]]:
    all_files = list(files)
    target = [f for f in all_files if f in set(target_files)]
    if not target:
        raise ValueError("No target files found in input matrices.")

    if background_files is None:
        background = [f for f in all_files if f not in set(target)]
    else:
        background = [f for f in all_files if f in set(background_files)]

    if not background:
        raise ValueError("No background files available after filtering.")
    return target, background


def _compute_feature_pvalues(
    target_values: np.ndarray,
    background_values: np.ndarray,
    *,
    test: _TestKind = "wilcoxon",
) -> np.ndarray:
    n_features = target_values.shape[1]
    pvals = np.ones(n_features, dtype=float)

    for j in range(n_features):
        a = target_values[:, j]
        b = background_values[:, j]
        a = a[~np.isnan(a)]
        b = b[~np.isnan(b)]
        if a.size == 0 or b.size == 0:
            pvals[j] = 1.0
            continue

        if test == "wilcoxon":
            if np.all(a == a[0]) and np.all(b == b[0]) and a[0] == b[0]:
                pvals[j] = 1.0
                continue
            try:
                _, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            except ValueError:
                p = 1.0
        else:
            _, p = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
            if np.isnan(p):
                p = 1.0
        pvals[j] = float(p)
    return pvals


def compute_commonality(
    prevalence_matrix: pd.DataFrame,
    intensity_matrix: pd.DataFrame,
    *,
    target_files: Sequence[str],
    background_files: Sequence[str] | None = None,
    min_prevalence_in: float = 0.20,
    min_prevalence_gap: float = 0.10,
    min_log2fc_intensity: float = 0.58,
    max_pvalue: float = 0.05,
    min_target_files_pass: int = 2,
    min_target_files_pass_intensity: int | None = None,
    file_prevalence_floor: float | None = None,
    test: _TestKind = "wilcoxon",
    eps: float = 1e-12,
) -> pd.DataFrame:
    """在候选文件集合与背景文件集合之间计算共性统计量。"""
    if prevalence_matrix.empty or intensity_matrix.empty:
        raise ValueError("Input matrices must be non-empty.")
    if list(prevalence_matrix.index) != list(intensity_matrix.index):
        raise ValueError("prevalence_matrix and intensity_matrix must share row index.")

    feat_cols = list(prevalence_matrix.columns)
    if feat_cols != list(intensity_matrix.columns):
        raise ValueError("prevalence_matrix and intensity_matrix must share feature columns.")

    target, background = _resolve_target_background_files(
        files=list(prevalence_matrix.index),
        target_files=target_files,
        background_files=background_files,
    )
    if min_target_files_pass < 1:
        raise ValueError("min_target_files_pass must be >= 1.")
    if min_target_files_pass_intensity is not None and min_target_files_pass_intensity < 1:
        raise ValueError("min_target_files_pass_intensity must be >= 1 when provided.")

    target_prev = prevalence_matrix.loc[target]
    background_prev = prevalence_matrix.loc[background]
    target_int = intensity_matrix.loc[target]
    background_int = intensity_matrix.loc[background]

    prev_in = target_prev.mean(axis=0)
    prev_out = background_prev.mean(axis=0)
    prev_gap = prev_in - prev_out

    int_in = target_int.median(axis=0)
    int_out = background_int.median(axis=0)
    log2fc = np.log2((int_in + eps) / (int_out + eps))

    local_floor = min_prevalence_in if file_prevalence_floor is None else float(file_prevalence_floor)
    pass_count_prev = (target_prev >= local_floor).sum(axis=0).astype(int)

    # 文件级强度一致性：逐个 target 文件与 background 汇总强度（中位数）做比较，
    # 防止某些 target 文件强度过低但被组均值/组中位数掩盖。
    # 通过条件：target_file_intensity > background_median_intensity
    pass_count_int = target_int.gt(int_out, axis=1).sum(axis=0).astype(int)
    min_pass_int = (
        int(min_target_files_pass)
        if min_target_files_pass_intensity is None
        else int(min_target_files_pass_intensity)
    )

    pvals = _compute_feature_pvalues(
        target_values=target_int.to_numpy(dtype=float),
        background_values=background_int.to_numpy(dtype=float),
        test=test,
    )
    qvals = bh_fdr(pvals)

    out = pd.DataFrame(
        {
            "feature": feat_cols,
            "prevalence_in": prev_in.to_numpy(dtype=float),
            "prevalence_out": prev_out.to_numpy(dtype=float),
            "prevalence_gap": prev_gap.to_numpy(dtype=float),
            "intensity_in": int_in.to_numpy(dtype=float),
            "intensity_out": int_out.to_numpy(dtype=float),
            "log2FC_intensity": np.asarray(log2fc, dtype=float),
            "p_value": pvals,
            "q_value": qvals,
            "target_files_pass_prevalence": pass_count_prev.to_numpy(dtype=int),
            "target_files_pass_intensity": pass_count_int.to_numpy(dtype=int),
            "n_target_files": len(target),
            "n_background_files": len(background),
        }
    )

    out["pass_prevalence_in"] = out["prevalence_in"] >= float(min_prevalence_in)
    out["pass_prevalence_gap"] = out["prevalence_gap"] >= float(min_prevalence_gap)
    out["pass_log2fc"] = out["log2FC_intensity"] >= float(min_log2fc_intensity)
    out["pass_pvalue"] = out["p_value"] <= float(max_pvalue)
    out["pass_target_files_prevalence"] = out["target_files_pass_prevalence"] >= int(min_target_files_pass)
    out["pass_target_files_intensity"] = out["target_files_pass_intensity"] >= int(min_pass_int)

    out["is_common"] = (
        out["pass_prevalence_in"]
        & out["pass_prevalence_gap"]
        & out["pass_log2fc"]
        & out["pass_pvalue"]
        & out["pass_target_files_prevalence"]
        & out["pass_target_files_intensity"]
    )
    out["neg_log10_p"] = -np.log10(np.clip(out["p_value"], np.nextafter(0.0, 1.0), 1.0))
    out["neg_log10_q"] = -np.log10(np.clip(out["q_value"], np.nextafter(0.0, 1.0), 1.0))

    return out.sort_values(["is_common", "p_value", "log2FC_intensity"], ascending=[False, True, False]).reset_index(
        drop=True
    )


def rank_common_features(
    commonality_table: pd.DataFrame,
    *,
    top_n: int = 50,
    score_weights: tuple[float, float, float] = (0.4, 0.3, 0.3),
    common_only: bool = True,
) -> pd.DataFrame:
    """按检出率、检出率差、强度效应的加权分数对特征排序。"""
    required = {"feature", "prevalence_in", "prevalence_gap", "log2FC_intensity", "is_common"}
    missing = sorted(required - set(commonality_table.columns))
    if missing:
        raise ValueError(f"Missing columns in commonality_table: {missing}")

    df = commonality_table.copy()
    if common_only:
        df = df[df["is_common"]]
    if df.empty:
        return df.head(0).copy()

    w1, w2, w3 = score_weights
    s1 = df["prevalence_in"].clip(lower=0.0, upper=1.0)
    s2 = df["prevalence_gap"].clip(lower=0.0)
    s3 = df["log2FC_intensity"].clip(lower=0.0)

    # 将各分量归一化到 [0, 1]，避免某一量纲主导排序。
    def _norm01(x: pd.Series) -> pd.Series:
        hi = float(x.max())
        lo = float(x.min())
        if hi <= lo:
            return pd.Series(np.ones(len(x)), index=x.index)
        return (x - lo) / (hi - lo)

    df["score_commonality"] = w1 * _norm01(s1) + w2 * _norm01(s2) + w3 * _norm01(s3)
    df = df.sort_values(["score_commonality", "p_value"], ascending=[False, True]).reset_index(drop=True)
    return df.head(top_n).copy()


def plot_commonality_volcano(
    commonality_table: pd.DataFrame,
    *,
    title: str | None = None,
    save: str | Path | None = None,
    dpi: int = 300,
) -> plt.Axes:
    """绘制强度效应大小与显著性的散点图（共性火山图）。"""
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    df = commonality_table
    mask = df["is_common"].to_numpy(dtype=bool)
    ax.scatter(df.loc[~mask, "log2FC_intensity"], df.loc[~mask, "neg_log10_q"], s=10, alpha=0.35, label="non-common")
    ax.scatter(df.loc[mask, "log2FC_intensity"], df.loc[mask, "neg_log10_q"], s=18, alpha=0.85, label="common")
    ax.set_xlabel("log2FC (target/background intensity)")
    ax.set_ylabel("-log10(q-value)")
    ax.set_title(title or "Commonality Volcano")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()

    save_path = _to_save_path(save)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return ax


def plot_prevalence_scatter(
    commonality_table: pd.DataFrame,
    *,
    title: str | None = None,
    save: str | Path | None = None,
    dpi: int = 300,
) -> plt.Axes:
    """绘制每个特征在候选集合与背景集合中的检出率散点图。"""
    fig, ax = plt.subplots(figsize=(6.0, 6.0))
    df = commonality_table
    mask = df["is_common"].to_numpy(dtype=bool)
    ax.scatter(df.loc[~mask, "prevalence_out"], df.loc[~mask, "prevalence_in"], s=10, alpha=0.35, label="non-common")
    ax.scatter(df.loc[mask, "prevalence_out"], df.loc[mask, "prevalence_in"], s=18, alpha=0.85, label="common")
    ax.plot([0, 1], [0, 1], "--", linewidth=1.0, color="black", alpha=0.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Background prevalence")
    ax.set_ylabel("Target prevalence")
    ax.set_title(title or "Prevalence In vs Out")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()

    save_path = _to_save_path(save)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return ax


def plot_commonality_heatmap(
    matrix_by_file: pd.DataFrame,
    *,
    top_features: Iterable,
    file_to_set: dict[str, str] | None = None,
    cmap: str = "viridis",
    title: str | None = None,
    save: str | Path | None = None,
    dpi: int = 300,
) -> plt.Axes:
    """绘制 Top 特征在文件层面的热图（可传检出率或强度矩阵）。"""
    features = [f for f in top_features if f in matrix_by_file.columns]
    if not features:
        raise ValueError("No top_features found in matrix_by_file columns.")

    mat = matrix_by_file[features].copy()
    if file_to_set is not None:
        order = sorted(mat.index, key=lambda x: (file_to_set.get(x, "zzz"), x))
        mat = mat.loc[order]

    fig_h = max(4.0, min(0.35 * len(mat.index) + 2.0, 14.0))
    fig_w = max(6.0, min(0.4 * len(features) + 3.0, 18.0))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(mat, cmap=cmap, ax=ax)
    ax.set_xlabel("Feature")
    ax.set_ylabel("File")
    ax.set_title(title or "Top Common Features by File")
    fig.tight_layout()

    save_path = _to_save_path(save)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return ax


def plot_commonality_boxplot(
    intensity_matrix: pd.DataFrame,
    *,
    top_features: Sequence,
    target_files: Sequence[str],
    background_files: Sequence[str],
    ncols: int = 3,
    figsize: tuple[float, float] | None = None,
    save: str | Path | None = None,
    dpi: int = 300,
) -> tuple[plt.Figure, np.ndarray]:
    """绘制所选 Top 共性特征的文件层面强度箱线图。"""
    features = [f for f in top_features if f in intensity_matrix.columns]
    if not features:
        raise ValueError("No top_features found in intensity_matrix columns.")

    n = len(features)
    ncols = max(1, int(ncols))
    nrows = int(np.ceil(n / ncols))
    if figsize is None:
        figsize = (4.0 * ncols, 3.2 * nrows)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, squeeze=False)
    axes_flat = axes.ravel()

    target_set = set(target_files)
    background_set = set(background_files)

    for i, feat in enumerate(features):
        ax = axes_flat[i]
        vals_t = intensity_matrix.loc[intensity_matrix.index.isin(target_set), feat].to_numpy(dtype=float)
        vals_b = intensity_matrix.loc[intensity_matrix.index.isin(background_set), feat].to_numpy(dtype=float)
        long_df = pd.DataFrame(
            {
                "set": (["target"] * len(vals_t)) + (["background"] * len(vals_b)),
                "intensity": np.concatenate([vals_t, vals_b]),
            }
        )
        # showfliers=False: stripplot 已叠加每个文件的散点，避免离群空心圆与抖动散点重复且错位
        sns.boxplot(data=long_df, x="set", y="intensity", ax=ax, showfliers=False)
        sns.stripplot(
            data=long_df,
            x="set",
            y="intensity",
            ax=ax,
            color="black",
            size=3,
            alpha=0.6,
            jitter=0.15,
        )
        ax.set_title(str(feat))
        ax.set_xlabel("")

    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.tight_layout()
    save_path = _to_save_path(save)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig, axes
