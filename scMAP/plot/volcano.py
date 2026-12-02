"""Volcano plot (MetaboAnalyst Volcano.Anal style)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = ["plot_volcano"]


def _format_feature_label(value) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def compute_volcano_coordinates(
    de_table: pd.DataFrame,
    *,
    use_adj: bool = True,
    zero_p_spread: float = 25.0,
) -> pd.DataFrame:
    """Compute x/y coordinates used in volcano plotting.

    For exact zero p-values (floating underflow), spread their y values above the
    finite maximum using |stat| rank so points do not collapse at y=300.
    """
    required = {"log2FC", "p_value", "p_adj_BH"}
    missing = required.difference(de_table.columns)
    if missing:
        raise ValueError(f"de_table missing required columns: {sorted(missing)}")

    df = de_table.copy()
    p_col = "p_adj_BH" if use_adj else "p_value"
    y_col = "neg_log10_p_adj" if use_adj else "neg_log10_p"
    p_vals = df[p_col].to_numpy(dtype=float)

    if y_col in df.columns:
        y = df[y_col].to_numpy(dtype=float)
    else:
        y = -np.log10(np.clip(p_vals, np.nextafter(0.0, 1.0), 1.0))
    zero_mask = p_vals <= 0.0

    if np.any(zero_mask):
        finite_y = y[~zero_mask]
        base_y = float(np.max(finite_y)) if finite_y.size > 0 else 300.0
        n_zero = int(np.sum(zero_mask))

        spread = np.linspace(1.0, max(1.0, float(zero_p_spread)), n_zero)
        if "stat" in df.columns:
            zero_stat = np.abs(df.loc[zero_mask, "stat"].to_numpy(dtype=float))
            zero_stat = np.nan_to_num(zero_stat, nan=-np.inf)
            order = np.argsort(zero_stat)
            spread_ordered = np.empty_like(spread)
            spread_ordered[order] = spread
            spread = spread_ordered
        y[zero_mask] = base_y + spread

    return pd.DataFrame(
        {
            "volcano_x": df["log2FC"].to_numpy(dtype=float),
            "volcano_y": y,
            "is_zero_p": zero_mask,
        },
        index=df.index,
    )


def plot_volcano(
    de_table: pd.DataFrame,
    *,
    log2fc_cutoff: float = 1.0,
    p_cutoff: float = 0.05,
    use_adj: bool = True,
    label_top_n: int = 10,
    label_features: list | tuple | None = None,
    label_match_tol: float = 1e-6,
    label_fontsize: float = 8.0,
    zero_p_spread: float = 25.0,
    title: str | None = None,
    save: str | Path | None = None,
    figsize: tuple[float, float] = (7.5, 6.5),
    dpi: int = 200,
    show: bool = False,
) -> plt.Figure:
    """Volcano plot from a differential table produced by ``differential_test``.

    The y-axis uses ``-log10(p_adj_BH)`` when ``use_adj=True``, otherwise raw p.
    Significant features are colored by log2FC sign (red = up in g1, blue = up in g2).
    """
    required = {"feature", "log2FC", "p_value", "p_adj_BH"}
    missing = required.difference(de_table.columns)
    if missing:
        raise ValueError(f"de_table missing required columns: {sorted(missing)}")

    df = de_table.copy()
    p_col = "p_adj_BH" if use_adj else "p_value"
    coords = compute_volcano_coordinates(df, use_adj=use_adj, zero_p_spread=zero_p_spread)
    df["_x"] = coords["volcano_x"]
    df["_y"] = coords["volcano_y"]

    sig = df[p_col] < p_cutoff
    up = sig & (df["_x"] >= log2fc_cutoff)
    down = sig & (df["_x"] <= -log2fc_cutoff)
    ns = ~(up | down)

    fig, ax = plt.subplots(figsize=figsize)
    z_sc = 1
    ax.scatter(
        df.loc[ns, "_x"],
        df.loc[ns, "_y"],
        s=12,
        c="#bdbdbd",
        alpha=0.7,
        linewidths=0,
        label="ns",
        zorder=z_sc,
        rasterized=False,
    )
    ax.scatter(
        df.loc[down, "_x"],
        df.loc[down, "_y"],
        s=20,
        c="#377eb8",
        alpha=0.85,
        linewidths=0,
        label="down",
        zorder=z_sc,
        rasterized=False,
    )
    ax.scatter(
        df.loc[up, "_x"],
        df.loc[up, "_y"],
        s=20,
        c="#e41a1c",
        alpha=0.85,
        linewidths=0,
        label="up",
        zorder=z_sc,
        rasterized=False,
    )

    ax.axhline(-np.log10(p_cutoff), color="grey", linestyle="--", linewidth=0.8, zorder=z_sc - 1)
    ax.axvline(log2fc_cutoff, color="grey", linestyle="--", linewidth=0.8, zorder=z_sc - 1)
    ax.axvline(-log2fc_cutoff, color="grey", linestyle="--", linewidth=0.8, zorder=z_sc - 1)

    if label_features is not None:
        label_features = [str(x).strip() for x in label_features if str(x).strip()]
        if label_features:
            label_set = set(label_features)
            sig_df = df[up | down].copy()
            sig_df["_label_fmt"] = sig_df["feature"].map(_format_feature_label)
            sig_df["_label_raw"] = sig_df["feature"].astype(str)
            mask = (sig_df["_label_fmt"].isin(label_set)) | (sig_df["_label_raw"].isin(label_set))

            # Numeric fuzzy match: supports manual values with tiny trailing-digit differences.
            feature_num = pd.to_numeric(sig_df["feature"], errors="coerce").to_numpy(dtype=float)
            query_num = []
            for q in label_features:
                try:
                    query_num.append(float(q))
                except (TypeError, ValueError):
                    continue
            if query_num:
                qvals = np.asarray(query_num, dtype=float)
                diff = np.abs(feature_num[:, None] - qvals[None, :])
                mask = mask | np.isfinite(diff).any(axis=1) & (diff <= float(label_match_tol)).any(axis=1)

            top = sig_df[mask]
        else:
            top = df.iloc[0:0]
    elif label_top_n > 0:
        sig_df = df[up | down].copy()
        sig_df["_rank"] = sig_df["_y"].rank(ascending=False, method="first")
        top = sig_df.nsmallest(label_top_n, "_rank")
    else:
        top = df.iloc[0:0]

    for _, row in top.iterrows():
        ax.annotate(
            _format_feature_label(row["feature"]),
            xy=(row["_x"], row["_y"]),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=label_fontsize,
            color="black",
            zorder=z_sc + 2,
        )

    ax.set_xlabel("log2 Fold Change")
    ax.set_ylabel(f"-log10 ({'p_adj_BH' if use_adj else 'p'})")
    if title:
        ax.set_title(title)
    leg = ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        fontsize=8,
        frameon=True,
        fancybox=False,
        edgecolor="0.75",
        facecolor="white",
        framealpha=0.95,
    )
    leg.set_zorder(25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=(0.0, 0.0, 0.82, 1.0))

    if save is not None:
        save = Path(save)
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
