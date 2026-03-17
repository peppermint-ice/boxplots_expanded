# forest_quality_from_csv_styled.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
from config import paths

# Use your figure palettes
from palette import FIG_COLORS


# ---------------------------------------------------------------------
# SAME font logic as chrono plot
# ---------------------------------------------------------------------
REF_H = 28
REF_FIGMA_FONT_PX = 84.33
CSS_DPI = 96
PT_PER_INCH = 72

def compute_font_pt_from_figheight(fig_h: float) -> float:
    scale = fig_h / REF_H
    target_px = REF_FIGMA_FONT_PX * scale
    return target_px * (PT_PER_INCH / CSS_DPI)

def apply_global_font(font_pt: float) -> None:
    plt.rcParams.update({
        "font.size": font_pt,
        "axes.titlesize": font_pt,
        "axes.labelsize": font_pt,
        "xtick.labelsize": font_pt,
        "ytick.labelsize": font_pt,
        "legend.fontsize": font_pt,
        "legend.title_fontsize": font_pt,
        "mathtext.default": "regular",
    })


# ---------------------------------------------------------------------
# Global style (match yield/fruits feel)
# ---------------------------------------------------------------------
def apply_global_style(fig_h_in: float):
    font_pt = compute_font_pt_from_figheight(fig_h_in)
    apply_global_font(font_pt)

    plt.rcParams.update({
        # lines / markers
        "lines.linewidth": 2.8,
        "lines.markersize": 9,

        # axes
        "axes.linewidth": 2.5,
        "axes.titlepad": 18,
        "axes.labelpad": 14,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",

        # ticks
        "xtick.major.width": 2.2,
        "ytick.major.width": 2.2,
        "xtick.major.size": 8,
        "ytick.major.size": 8,

        # grid
        "grid.linewidth": 1.2,
        "grid.alpha": 0.35,
    })


# ---------- Read ----------
CSV_PATH = paths["quality_dunnett"]
df = pd.read_csv(CSV_PATH)

# ---------- Robust column picking ----------
cols = {c.lower(): c for c in df.columns}
def pick(*cands):
    for c in cands:
        if c in cols:
            return cols[c]
    raise KeyError(f"Missing any of: {cands}")

season_col   = pick("season")
feature_col  = pick("cultivar", "cv", "variety")   # in THIS file this behaves like "feature"
treat_col    = pick("treatment", "treat")
est_col      = pick("estimate", "est", "coef", "diff", "difference")
lwr_col      = pick("lwr", "lower", "lower_ci", "ci_low", "lo", "lower.bound")
upr_col      = pick("upr", "upper", "upper_ci", "ci_high", "hi", "upper.bound")
p_col        = pick("p_adj", "p_dunnett", "padj", "p", "pvalue")

df = df.rename(columns={
    season_col: "season",
    feature_col: "feature",
    treat_col: "treatment",
    est_col: "estimate",
    lwr_col: "lwr",
    upr_col: "upr",
    p_col: "p_adj",
}).copy()

# ---------- Normalize labels ----------
def norm_label(s: pd.Series) -> pd.Series:
    raw = s.astype(str).str.strip()
    key = raw.str.lower()

    mapping = {
        "tss": "TSS",
        "ph": "pH",
        "citric acid": "Citric Acid",
        "ascorbic acid": "Ascorbic Acid",
    }
    mapped = key.map(mapping)
    return np.where(pd.Series(mapped).notna(), mapped, raw)

df["season"]    = df["season"].astype(str).str.strip().str.lower()
df["treatment"] = df["treatment"].astype(str).str.strip().str.upper()
df["feature"]   = norm_label(df["feature"])

df = df[df["treatment"].isin(["LR15%", "LR30%", "LR90%"])].copy()

feature_order = ["TSS", "pH", "Citric Acid", "Ascorbic Acid"]
treat_order   = ["LR15%", "LR30%", "LR90%"]

df["feature"]   = pd.Categorical(df["feature"], categories=feature_order, ordered=True)
df["treatment"] = pd.Categorical(df["treatment"], categories=treat_order, ordered=True)

treat_linestyle = {"LR15%": "solid", "LR30%": "solid", "LR90%": "solid"}


# ---------------------------------------------------------------------
# FIG_COLORS mapping for features (as you requested)
# ---------------------------------------------------------------------
FEATURE_TO_FIGCOLOR = {
    "TSS": "Ochre",
    "pH": "Plum",
    "Citric Acid": "Indigo",
    "Ascorbic Acid": "Teal",  # you wrote "Seal" -> assuming "Slate"
}

def band_shades_for_feature(feat: str):
    """Use [1:4] (i.e., [1],[2],[3]) for the three background stripes."""
    pal = FIG_COLORS[FEATURE_TO_FIGCOLOR[feat]]
    return pal[1:4]

def line_color_for_feature(feat: str):
    """Use [4] for lines/points."""
    pal = FIG_COLORS[FEATURE_TO_FIGCOLOR[feat]]
    return pal[4]


def plot_forest_for_season(dfin: pd.DataFrame, season_key: str, outpath: str):
    d = (
        dfin[dfin["season"] == season_key]
        .sort_values(["feature", "treatment"])
        .copy()
    )
    if d.empty:
        print(f"[skip] No rows for season='{season_key}'")
        return None

    # ---- Match your yield/fruits overall sizing feel ----
    # If you want EXACTLY the same as your left yield plot, use (20.48, 13.165).
    FIGSIZE = (20.48, 13.165)
    apply_global_style(fig_h_in=FIGSIZE[1])

    season_label = {"summer": "Exp. #1", "winter": "Exp. #2"}.get(season_key, season_key)

    d["row_label"] = d["treatment"].astype(str)
    d["y"] = np.arange(len(d))[::-1]

    xmin = np.nanmin(d["lwr"].values)
    xmax = np.nanmax(d["upr"].values)
    span = (xmax - xmin) if np.isfinite(xmax - xmin) and (xmax - xmin) > 0 else 1.0
    pad_right = xmax + 0.18 * span

    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # y limits first (so bands align perfectly)
    y_min_all = d["y"].min() - 0.5
    y_max_all = d["y"].max() + 0.5
    ax.set_ylim(y_min_all, y_max_all)

    # --- Background blocks per feature: 3 stripes using [1:4] ---
    for feat in feature_order:
        rows = d[d["feature"] == feat]
        if rows.empty:
            continue
        y0 = rows["y"].min() - 0.5
        y1 = rows["y"].max() + 0.5

        shades = band_shades_for_feature(feat)  # [1],[2],[3]
        y_edges = np.linspace(y1, y0, 4)
        for i, shade in enumerate(shades):
            ax.axhspan(y_edges[i], y_edges[i+1], facecolor=shade, alpha=1.0, zorder=0)

    # Reference line + grid (same vibe as yield)
    ax.axvline(0, linestyle="--", color="0.5", linewidth=2.0, zorder=1)
    ax.grid(True, axis="y", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.grid(True, axis="x", linestyle=":", linewidth=1.0, alpha=0.7)

    # CI lines + points (line color [4])
    for _, r in d.iterrows():
        feat = str(r["feature"])
        col = line_color_for_feature(feat)
        ls  = treat_linestyle.get(str(r["treatment"]), "solid")
        ax.plot([r["lwr"], r["upr"]], [r["y"], r["y"]], color=col, linewidth=3.0, linestyle=ls, zorder=2)
        ax.plot(r["estimate"], r["y"], marker="o", markersize=10, color=col, zorder=3)

    # p-values
    def fmt_p(p):
        if pd.isna(p):
            return "p = NA"
        if p < 0.001:
            return "p < 0.001"
        return f"p = {p:.3f}"

    for yi, p in zip(d["y"].values, d["p_adj"].values):
        star = "*" if pd.notna(p) and p < 0.05 else ""
        ax.text(pad_right, yi, f"{fmt_p(p)}{star}", va="center", ha="left", color="black")

    # y ticks
    ax.set_yticks(d["y"].values)
    ax.set_yticklabels(d["row_label"].values)

    # Feature labels on the left (use global font size — no hardcoding)
    trans = ax.get_yaxis_transform()
    feature_label_override = {
        "Ascorbic Acid": "Ascorbic\nAcid",
        "Citric Acid": "Citric\nAcid",
    }

    for feat in feature_order:
        rows = d[d["feature"] == feat]
        if rows.empty:
            continue
        y_mid = rows["y"].mean()
        text = feature_label_override.get(feat, feat)
        ax.text(
            -0.18, y_mid, text,
            transform=trans, rotation=90,
            va="center", ha="center",
            linespacing=1.15, zorder=4
        )

    ax.set_xlim(xmin - 0.05 * span, xmax + 0.45 * span)

    ax.set_xlabel("Treatment – Control difference 95% CI (%)")
    ax.set_title("Fruit quality — LR Treatments vs Control")

    # Save like your yield plots (no bbox_inches tight; deterministic framing)
    fig.savefig(outpath, dpi=600, facecolor="white")
    plt.tight_layout()
    plt.show()
    return outpath


# ---------- Make plot ----------
plot_summer = plot_forest_for_season(df, "summer", "forest_quality_summer.png")
print("Saved:", plot_summer)
