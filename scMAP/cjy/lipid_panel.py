"""Exploratory within-event lipid composition contrasts for three organoid files."""
from itertools import combinations
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, kruskal, mannwhitneyu

from .assessment import GROUPS, _load
from .figures import GROUP_COLORS, STYLE, _save


def _lipids(reference, columns):
    ref = pd.read_csv(reference)
    ref = ref[ref["Theoretical mass, m/z"].isin(columns)]
    features = []
    for mz, rows in ref.groupby("Theoretical mass, m/z"):
        labels = rows["Metabolites assignment"].str.strip().drop_duplicates()
        if len(labels) != 1 or "M+H" not in set(rows.Formula):
            continue
        name = labels.iloc[0]
        # Exclude mixed assignments; preserve ether/plasmalogen and sphingoid prefixes.
        match = re.fullmatch(r"([A-Za-z]+)\((P-|O-|d|t)?(\d+):(\d+)(/0:0)?\)", str(name))
        if match:
            lipid, prefix, carbons, double_bonds, lyso = match.groups()
            if lyso and not lipid.startswith("Lyso"):
                continue
            features.append((lipid + (prefix or ""), int(carbons), int(double_bonds), name, mz))
    return sorted(features)


def _candidates(features):
    for low, high in combinations(features, 2):
        family, c, db, _, _ = low
        if family != high[0]:
            continue
        if db == high[2] and high[1] - c == 2:
            dimension = "chain length"
        elif c == high[1] and high[2] - db in (1, 2):
            dimension = "unsaturation"
        else:
            continue
        yield dict(pair=f"{high[3]} / {low[3]}", family=family, dimension=dimension,
                   carbon_difference=high[1]-c, double_bond_difference=high[2]-db,
                   numerator_mz=high[4], denominator_mz=low[4])


def _stars(q):
    if pd.isna(q):
        return ""
    for limit, symbol in [(0.0001, "****"), (0.001, "***"), (0.01, "**"), (0.05, "*")]:
        if q < limit:
            return symbol
    return "ns"


def _adjust(frame, raw_col, adjusted_col):
    frame[adjusted_col] = np.nan
    valid = frame[raw_col].notna()
    if valid.any():
        frame.loc[valid, adjusted_col] = false_discovery_control(frame.loc[valid, raw_col], method="bh")
    frame["stars"] = frame[adjusted_col].map(_stars)


def _select(tests, min_fold, max_pairs):
    pool = tests.loc[(tests.kw_q < 0.05) & (tests.median_fold >= min_fold)].copy()
    chosen, dimensions, families, peaks = [], set(), set(), set()
    while len(chosen) < max_pairs and not pool.empty:
        pool["new_dimension"] = ~pool.dimension.isin(dimensions)
        pool["new_family_axis"] = [(f, d) not in families for f, d in zip(pool.family, pool.dimension)]
        row = pool.sort_values(["new_dimension", "new_family_axis", "rank_effect", "min_coverage", "pair"],
                               ascending=[False, False, False, False, True]).iloc[0]
        chosen.append(row.name)
        dimensions.add(row.dimension)
        families.add((row.family, row.dimension))
        peaks.update([row.numerator_mz, row.denominator_mz])
        pool = pool.loc[~(pool.numerator_mz.isin(peaks) | pool.denominator_mz.isin(peaks))].copy()
    return tests.loc[chosen].copy()


def _plot(panel, values, folder, show):
    with plt.rc_context(STYLE):
        cols = min(2, max(1, len(panel)))
        rows = max(1, (len(panel)+cols-1)//cols)
        fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=(3.55*cols, 2.85*rows),
                                 layout="constrained")
        for ax in axes.flat:
            ax.set_visible(False)
        if panel.empty:
            axes[0, 0].set_visible(True)
            axes[0, 0].set_axis_off()
            axes[0, 0].text(0.5, 0.5, "No pair met the panel criteria", ha="center")
        rng = np.random.default_rng(7)
        for ax, row in zip(axes.flat, panel.itertuples()):
            ax.set_visible(True)
            labels = []
            for i, (group, color) in enumerate(zip(GROUPS, GROUP_COLORS)):
                group_values = values[row.pair].loc[group]
                y = group_values.dropna()
                labels.append(f"{group}\n{len(y)}/{len(group_values)}")
                ax.scatter(i+rng.uniform(-0.22, 0.22, len(y)), y, color=color,
                           s=5, alpha=0.35, linewidths=0)
                ax.boxplot(y, positions=[i], widths=0.32, showfliers=False,
                           medianprops={"color": "#161616", "linewidth": 1.5})
            ax.set_xticks(range(len(GROUPS)), labels)
            ax.set(ylabel="log₂ signal ratio")
            ax.set_title(f"{row.pair}\n{row.dimension.capitalize()}   ·   KW {row.stars}", loc="left")
        fig.supxlabel("Co-detected / exported events per file   ·   Event-level KW, BH-adjusted", fontsize=8)
        _save(fig, folder, "lipid_ratio_panel", show)


def run_lipid_panel(output, reference, norm="gmean", *, min_coverage=0.70, min_events=20,
                    min_fold=1.25, max_pairs=4, show=True):
    """Test chemistry-defined pairs; return the selected panel with group-specific coverage."""
    if not 0 < min_coverage <= 1 or min_events < 5 or min_fold < 1 or max_pairs < 1:
        raise ValueError("Check coverage, minimum event count, fold difference and panel size.")
    matrix = _load(output, norm)
    log_signal = np.log2(matrix.where(matrix.gt(0)))
    folder = Path(output) / "assessment" / norm / "lipid_panel"
    folder.mkdir(parents=True, exist_ok=True)
    records, contrasts, values = [], [], {}
    for row in _candidates(_lipids(reference, matrix.columns)):
        ratio = log_signal[row["numerator_mz"]] - log_signal[row["denominator_mz"]]
        groups = {g: ratio.loc[g].dropna() for g in GROUPS}
        coverages, medians = [], []
        for group, observed in groups.items():
            count = len(ratio.loc[group])
            coverage = len(observed) / count
            median = observed.median()
            row.update({f"n_{group}": len(observed), f"total_{group}": count,
                        f"coverage_{group}": coverage, f"median_log2_{group}": median})
            coverages.append(coverage)
            medians.append(median)
        row.update(min_coverage=min(coverages), kw_p=np.nan, kw_H=np.nan,
                   rank_effect=np.nan, median_fold=np.nan)
        records.append(row)
        if min(coverages) < min_coverage or min(map(len, groups.values())) < min_events:
            continue
        values[row["pair"]] = ratio
        h, p = (0., 1.) if ratio.nunique() == 1 else kruskal(*groups.values())
        n = sum(map(len, groups.values()))
        k = len(groups)
        row.update(kw_p=p, kw_H=h, rank_effect=max(0., (h-k+1)/(n-k)),
                   median_fold=2**(max(medians)-min(medians)))
        for a, b in combinations(GROUPS, 2):
            p_ab = mannwhitneyu(groups[a], groups[b], alternative="two-sided", method="asymptotic").pvalue
            contrasts.append(dict(pair=row["pair"], first=a, second=b, mw_p=p_ab,
                                  median_log2_difference=groups[a].median()-groups[b].median()))
    if not records:
        raise ValueError("No lipid pairs match the reference annotations and matrix m/z columns.")
    tests = pd.DataFrame(records)
    _adjust(tests, "kw_p", "kw_q")
    panel = _select(tests, min_fold, max_pairs)
    tests["selected"] = tests.index.isin(panel.index)
    pairwise = pd.DataFrame(contrasts, columns=["pair", "first", "second", "mw_p", "median_log2_difference"])
    _adjust(pairwise, "mw_p", "mw_q")
    pairwise["selected"] = pairwise.pair.isin(panel.pair)
    panel_values = pd.DataFrame({p: values[p] for p in panel.pair}, index=matrix.index)
    tests.to_csv(folder / "all_candidate_pairs.csv", index=False)
    pairwise.to_csv(folder / "pairwise_tests.csv", index=False)
    panel.to_csv(folder / "selected_panel.csv", index=False)
    panel_values.to_csv(folder / "cell_log2_ratios.csv")
    _plot(panel, panel_values, folder, show)
    return panel[["pair", "dimension", "min_coverage", "median_fold", "kw_q", "stars",
                  *[f"median_log2_{g}" for g in GROUPS]]].reset_index(drop=True)
