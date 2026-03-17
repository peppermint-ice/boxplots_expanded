"""
Forest plots of treatment effects vs Control (C) by season with:
- Points = mean difference (T? − C) and 95% CI (Welch)
- ★ marker for p < .05
- Short thick ticks at ±(tcrit × SE) per row (exact Welch threshold)
- Dotted vertical lines at ±MDD per cultivar block (n=5 heuristic)
- p-values printed to the right

Input: yield.csv with columns at least: season, cultivar, treatment, yield or yield_per_plant
Name map for cultivars (applied globally):
  hahms -> Hahms Gelbe
  mohammed -> Mohammed
  red_robin -> Red Robin
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import t as t_dist
from config import paths

# ----------------------------
# Config
# ----------------------------
YIELD_CSV = paths['yield_total']        # path to your master yield file
OUT_DIR   = "plots_out"        # directory to save figures & tables
CULTIVAR_ORDER = ["Hahms Gelbe", "Mohammed", "Red Robin"]  # display order
TREAT_ORDER = {"T1": 0, "T2": 1, "T3": 2}                  # within-cultivar order
ALPHA = 0.05
N_FOR_MDD = 5  # assumed n per group for the MDD heuristic (your request)

# ----------------------------
# Helpers: normalization
# ----------------------------
def norm_treatment(s: pd.Series) -> pd.Series:
    return (s.astype(str).str.strip()
            .str.replace("control", "C", case=False)
            .str.replace("ctrl", "C", case=False)
            .str.replace(r"\bc\b", "C", case=False, regex=True)
            .str.upper()
            .str.replace(" ", ""))

def norm_cultivar(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    mapping = {
        "hahms": "Hahms Gelbe",
        "hahms gelbe": "Hahms Gelbe",
        "mohammed": "Mohammed",
        "red_robin": "Red Robin",
        "red robin": "Red Robin",
    }
    # Keep already-normalized names as-is
    lower = s.str.lower()
    mapped = lower.map(mapping)
    return np.where(mapped.notna(), mapped, s)

# ----------------------------
# Welch contrast: T? − C
# ----------------------------
def welch_stats(x: np.ndarray, y: np.ndarray, alpha=ALPHA):
    """
    Two-sample Welch's t for mean difference (x - y).
    Returns: dict(diff, lo, hi, p, df, n_treat, n_ctrl)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return dict(diff=np.nan, lo=np.nan, hi=np.nan, p=np.nan, df=np.nan,
                    n_treat=nx, n_ctrl=ny)

    mx, my = x.mean(), y.mean()
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    se = np.sqrt(vx/nx + vy/ny)
    # Guard against zero/NaN se
    if not np.isfinite(se) or se == 0:
        return dict(diff=mx-my, lo=np.nan, hi=np.nan, p=np.nan, df=np.nan,
                    n_treat=nx, n_ctrl=ny)

    df_w = (vx/nx + vy/ny)**2 / ((vx**2)/((nx**2)*(nx-1)) + (vy**2)/((ny**2)*(ny-1)))
    tval = (mx - my) / se
    pval = 2 * (1 - t_dist.cdf(abs(tval), df=df_w))
    tcrit = t_dist.ppf(1 - alpha/2, df=df_w)
    lo, hi = (mx - my) - tcrit*se, (mx - my) + tcrit*se
    return dict(diff=mx-my, lo=lo, hi=hi, p=pval, df=df_w, n_treat=nx, n_ctrl=ny)

def row_welch_threshold(row) -> float:
    """
    Exact Welch per-row threshold (tcrit * SE), derived from CI and df:
    CI = diff ± tcrit*SE  =>  SE = (hi - lo) / (2*tcrit)
    """
    df = row.get("df", np.nan)
    lo = row.get("lo", np.nan)
    hi = row.get("hi", np.nan)
    if not np.isfinite(df) or not np.isfinite(lo) or not np.isfinite(hi):
        return np.nan
    tcrit = t_dist.ppf(0.975, df)
    if not np.isfinite(tcrit) or tcrit <= 0:
        return np.nan
    se = (hi - lo) / (2.0 * tcrit)
    return float(tcrit * se)

# ----------------------------
# MDD per cultivar×season (heuristic; n=5)
# ----------------------------
def pooled_within_sd(values_by_group: list[np.ndarray]) -> float:
    """Pooled SD across groups (each with len >= 2)."""
    s2s = [np.var(g, ddof=1) for g in values_by_group]
    ns  = [len(g) for g in values_by_group]
    num = np.sum([(n-1)*s2 for n, s2 in zip(ns, s2s)])
    den = np.sum([n-1 for n in ns])
    if den <= 0:
        return np.nan
    return float(np.sqrt(num / den))

def mdd_for_cultivar_season(sd_pooled: float, n=N_FOR_MDD, alpha=ALPHA) -> float:
    """Two-sided MDD at alpha with equal n in both groups (df = 2n-2)."""
    if not np.isfinite(sd_pooled):
        return np.nan
    df_equal = 2*n - 2
    tcrit = t_dist.ppf(1 - alpha/2, df=df_equal)
    return float(tcrit * np.sqrt(2 * sd_pooled**2 / n))

# ----------------------------
# Main: compute contrasts & plots
# ----------------------------
def compute_contrasts_and_mdd(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a dataframe with per-season×cultivar×treatment contrasts vs C,
    95% CI, p, df, and MDD merged in; plus per-row Welch threshold.
    """
    rows = []
    for season in sorted(df["season"].unique()):
        sub_s = df[df["season"] == season]
        for cultivar in sorted(sub_s["cultivar"].unique()):
            sc = sub_s[sub_s["cultivar"] == cultivar]
            # Control
            Cvals = sc[sc["treatment"] == "C"][df._yield_col].dropna().values
            # MDD: pooled sd across all present groups with >=2 obs
            groups_vals = [g.dropna().values for _, g in sc.groupby("treatment")[df._yield_col]]
            groups_vals = [g for g in groups_vals if len(g) >= 2]
            sd_pool = pooled_within_sd(groups_vals) if groups_vals else np.nan
            mdd = mdd_for_cultivar_season(sd_pool)

            for tr in ["T1", "T2", "T3"]:
                Tvals = sc[sc["treatment"] == tr][df._yield_col].dropna().values
                stats = welch_stats(Tvals, Cvals)
                rows.append({
                    "season": season,
                    "cultivar": cultivar,
                    "treatment": tr,
                    **stats,
                    "MDD_at_alpha0.05_two_sided": mdd,
                    "significant(p<.05)": (stats["p"] < ALPHA) if np.isfinite(stats["p"]) else False,
                })

    out = pd.DataFrame(rows)
    # per-row exact Welch threshold from CI
    out["welch_threshold"] = out.apply(row_welch_threshold, axis=1)
    # order helper
    out["t_order"] = out["treatment"].map(TREAT_ORDER)
    return out

def fmt_p(p):
    if not np.isfinite(p):
        return "p = NA"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"

def plot_forest_unified_by_season(contrasts: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    for season in sorted(contrasts["season"].unique()):
        sub = contrasts[contrasts["season"] == season].copy()
        if sub.empty:
            continue

        # Build 9 rows: for each cultivar, T1/T2/T3
        blocks = []
        for cult in CULTIVAR_ORDER + [c for c in sub["cultivar"].unique() if c not in CULTIVAR_ORDER]:
            sc = sub[sub["cultivar"] == cult].copy()
            if sc.empty:
                continue
            sc = sc.sort_values("t_order")
            blocks.append(sc)
        plot_df = pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()
        if plot_df.empty:
            continue

        # y positions: top to bottom
        plot_df["y"] = np.arange(len(plot_df))[::-1]

        # Compute x-limits with margin for p-values
        lo_min = np.nanmin(plot_df["lo"].values)
        hi_max = np.nanmax(plot_df["hi"].values)
        x_range = (hi_max - lo_min) if np.isfinite(hi_max - lo_min) and (hi_max - lo_min) > 0 else 1.0
        left  = lo_min - 0.10 * x_range
        right = hi_max + 0.35 * x_range

        fig = plt.figure(figsize=(10, 6))
        ax = plt.gca()
        ax.set_xlim(left, right)

        # Zero line
        ax.axvline(0.0, linestyle='--')

        # Cultivar-level ±MDD dotted lines (span only that cultivar's 3 rows)
        for cult in plot_df["cultivar"].unique():
            block = plot_df[plot_df["cultivar"] == cult]
            if block.empty:
                continue
            y_low  = block["y"].min() - 0.4
            y_high = block["y"].max() + 0.4
            mvals = block["MDD_at_alpha0.05_two_sided"].dropna().unique()
            if len(mvals) == 1 and np.isfinite(mvals[0]):
                mdd = float(mvals[0])
                ax.vlines(+mdd, y_low, y_high, linestyles=':', linewidth=1)
                ax.vlines(-mdd, y_low, y_high, linestyles=':', linewidth=1)

        # Points + CIs + significance star + Welch threshold ticks + p-values
        for _, r in plot_df.iterrows():
            x, lo, hi, y = r["diff"], r["lo"], r["hi"], r["y"]

            # error bar needs positive lengths
            xerr_left  = x - lo if np.isfinite(x) and np.isfinite(lo) else np.nan
            xerr_right = hi - x if np.isfinite(x) and np.isfinite(hi) else np.nan
            ax.errorbar([x], [y], xerr=[[xerr_left], [xerr_right]], fmt='o')

            # significance star
            if isinstance(r.get("significant(p<.05)"), (bool, np.bool_)) and r["significant(p<.05)"]:
                ax.text(x, y, " ★", va="center", ha="left")

            # Welch per-row exact threshold ticks
            thr = r.get("welch_threshold", np.nan)
            if np.isfinite(thr) and thr > 0:
                ax.vlines(+thr, y-0.35, y+0.35, linewidth=2)
                ax.vlines(-thr, y-0.35, y+0.35, linewidth=2)

            # p-value printed to the right
            ax.text(hi_max + 0.15 * x_range, y, fmt_p(r.get("p", np.nan)),
                    va="center", ha="left")

        # y tick labels
        plot_df["label"] = plot_df["cultivar"].astype(str) + " " + plot_df["treatment"].astype(str) + "–C"
        ax.set_yticks(plot_df["y"].values)
        ax.set_yticklabels(plot_df["label"].values)

        ax.set_title(f"Treatment effects vs Control — {season} (all cultivars)")
        ax.set_xlabel("Difference in yield per plant vs Control (95% CI)")
        fig.tight_layout()

        # Save PNG (and PDF for print, optional)
        png_path = out_dir / f"forest_by_season_{season}_pvals.png"
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        pdf_path = out_dir / f"forest_by_season_{season}_pvals.pdf"
        # fig.savefig(pdf_path, bbox_inches="tight")
        # plt.close(fig)
        #
        # print(f"Saved: {png_path} and {pdf_path}")
        plt.show()

# ----------------------------
# Wire it up
# ----------------------------
def main():
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(YIELD_CSV)

    # Determine yield column
    ycol = "yield_per_plant" if "yield_per_plant" in df.columns else ("yield" if "yield" in df.columns else None)
    if ycol is None:
        raise RuntimeError("Expected a yield column named 'yield_per_plant' or 'yield' in yield.csv")

    # Normalize
    df["season"]    = df["season"].astype(str).str.lower().str.strip()
    df["treatment"] = norm_treatment(df["treatment"])
    df["cultivar"]  = norm_cultivar(df["cultivar"])

    # keep only expected treatments
    df = df[df["treatment"].isin(["C","T1","T2","T3"])].copy()

    # lightweight: attach chosen yield column name to df for helpers
    df._yield_col = ycol  # (simple attribute hack for convenience)

    # Compute contrasts and MDD, then export tables
    contrasts = compute_contrasts_and_mdd(df)
    contrasts.sort_values(["season","cultivar","t_order"]).to_csv(out_dir / "contrasts_with_mdd.csv", index=False)

    # Plot unified-by-season forest plots with p-values
    plot_forest_unified_by_season(contrasts, out_dir)

if __name__ == "__main__":
    main()
