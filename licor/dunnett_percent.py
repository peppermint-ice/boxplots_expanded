# forest_licor_from_csv_styled.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
from config import paths

# ---------- 1) Read & normalize ----------
plt.rcParams.update({'font.size': 24})
plt.rcParams.update({
    # ---- lines ----
    'lines.linewidth': 2.8,
    'lines.markersize': 9,

    # ---- axes ----
    'axes.linewidth': 2.5,
    'axes.titlepad': 18,
    'axes.labelpad': 14,

    # ---- ticks ----
    'xtick.major.width': 2.2,
    'ytick.major.width': 2.2,
    'xtick.major.size': 8,
    'ytick.major.size': 8,
    'xtick.minor.width': 1.8,
    'ytick.minor.width': 1.8,
    'xtick.minor.size': 5,
    'ytick.minor.size': 5,

    # ---- legend ----
    'legend.frameon': True,
    'legend.framealpha': 0.95,
    'legend.borderpad': 1.0,
    'legend.handlelength': 2.8,
    'legend.handletextpad': 1.0,

    # ---- grid ----
    'grid.linewidth': 1.4,
    'grid.alpha': 0.35,
})

CSV_PATH = paths['licor_dif_dunnett']
df = pd.read_csv(CSV_PATH)

# Choose which delta set to plot
list_bottom = ["Adyn_top-bottom", "Edyn_top-bottom", "gsw_top-bottom"]
list_middle = ["Adyn_top-middle", "Edyn_top-middle", "gsw_top-middle"]

# # <-- keep one of these blocks depending on what you want
# df = df[df['cultivar'].isin(list_bottom)].copy()
# DELTA_TITLE = "Δ = Top – Bottom"
# DELTA_SUFFIX = "Top, Bottom"

df = df[df['cultivar'].isin(list_middle)].copy()
DELTA_TITLE = "Δ = Top – Middle"
DELTA_SUFFIX = "Top, Middle"

# ---------- Robust columns ----------
cols = {c.lower(): c for c in df.columns}

def pick(*cands):
    for c in cands:
        if c in cols:
            return cols[c]
    raise KeyError(f"Missing any of: {cands}")

season_col   = pick("season")
cultivar_col = pick("cultivar", "cv", "variety")
treat_col    = pick("treatment", "treat")
est_col      = pick("estimate", "est", "coef", "diff", "difference")
lwr_col      = pick("lwr", "lower", "lower_ci", "ci_low", "lo", "lower.bound")
upr_col      = pick("upr", "upper", "upper_ci", "ci_high", "hi", "upper.bound")
p_col        = pick("p_adj", "p_dunnett", "padj", "p", "pvalue")

df = df.rename(columns={
    season_col: "season",
    cultivar_col: "cultivar",
    treat_col: "treatment",
    est_col: "estimate",
    lwr_col: "lwr",
    upr_col: "upr",
    p_col: "p_adj"
}).copy()

# ---------- Label normalization ----------
def norm_cultivar(s: pd.Series) -> pd.Series:
    raw = s.astype(str).str.strip().str.lower()

    mapping = {
        # LiCOR deltas (lowercase keys because raw is lowercase)
        "adyn_top-bottom": "Assimilation, Δ(Top, Bottom)",
        "adyn_top-middle": "Assimilation, Δ(Top, Middle)",
        "edyn_top-bottom": "Transpiration, Δ(Top, Bottom)",
        "edyn_top-middle": "Transpiration, Δ(Top, Middle)",
        "gsw_top-bottom": "Conductance, Δ(Top, Bottom)",
        "gsw_top-middle": "Conductance, Δ(Top, Middle)",
    }

    mapped = raw.map(mapping)
    return np.where(mapped.notna(), mapped, s)

df["season"]    = df["season"].astype(str).str.lower().str.strip()
df["treatment"] = df["treatment"].astype(str).str.upper().str.strip()
df["cultivar"]  = norm_cultivar(df["cultivar"])

# Keep only the three treatment contrasts
df = df[df["treatment"].isin(["LR15%", "LR30%", "LR90%"])].copy()

# ---------- Orders ----------
cult_order = [
    f"Assimilation, Δ({DELTA_SUFFIX})",
    f"Transpiration, Δ({DELTA_SUFFIX})",
    f"Conductance, Δ({DELTA_SUFFIX})",
]
treat_order = ["LR15%", "LR30%", "LR90%"]

df["cultivar"]  = pd.Categorical(df["cultivar"], categories=cult_order, ordered=True)
df["treatment"] = pd.Categorical(df["treatment"], categories=treat_order, ordered=True)

# ---------- 2) Aesthetics ----------
cult_colors = {
    f"Assimilation, Δ({DELTA_SUFFIX})":  "#1f77b4",
    f"Transpiration, Δ({DELTA_SUFFIX})": "#ff7f0e",
    f"Conductance, Δ({DELTA_SUFFIX})":   "#9467bd",
}
treat_linestyle = {"LR15%": "solid", "LR30%": "dashed", "LR90%": "dotted"}

def lighten(color, amount=0.90):
    """
    amount=0 -> original color
    amount=1 -> white
    """
    r, g, b = to_rgb(color)
    return (1 - (1 - r) * (1 - amount),
            1 - (1 - g) * (1 - amount),
            1 - (1 - b) * (1 - amount))

# Group legend (one entry per family)
legend_group_map = {
    f"Assimilation, Δ({DELTA_SUFFIX})":  "Assimilation",
    f"Transpiration, Δ({DELTA_SUFFIX})": "Transpiration",
    f"Conductance, Δ({DELTA_SUFFIX})":   "Conductance",
}
legend_colors = {
    "Assimilation":  "#1f77b4",
    "Transpiration": "#ff7f0e",
    "Conductance":   "#9467bd",
}

# For left-side vertical labels (short names)
left_label_override = {
    f"Assimilation, Δ({DELTA_SUFFIX})": "Assimilation",
    f"Transpiration, Δ({DELTA_SUFFIX})": "Transpiration",
    f"Conductance, Δ({DELTA_SUFFIX})": "Conductance",
}

# ---------- 3) Plot helper ----------
def plot_forest_for_season(dfin: pd.DataFrame, season_name: str, outpath: str, right_plot: bool = False):
    d = dfin[(dfin["season"] == season_name)].sort_values(["cultivar", "treatment"]).copy()
    if d.empty:
        print(f"[skip] No rows for season='{season_name}'")
        return None

    season_label = {"summer": "Exp. #1", "winter": "Exp. #2"}.get(season_name, season_name)

    # y ticks: ONLY treatment (exactly like reference)
    d["row_label"] = d["treatment"].astype(str)
    d["y"] = np.arange(len(d))[::-1]

    xmin = np.nanmin(d["lwr"].values)
    xmax = np.nanmax(d["upr"].values)
    span = xmax - xmin if np.isfinite(xmax - xmin) and (xmax - xmin) > 0 else 1.0

    if right_plot:
        yticks = False
        fig, ax = plt.subplots(figsize=(12, 9))
        pad_right = xmax + 0.18 * span
    else:
        yticks = True
        fig, ax = plt.subplots(figsize=(14, 9))
        pad_right = xmax + 0.17 * span

    # --- background blocks per cultivar (feature) ---
    for cv in cult_order:
        rows = d[d["cultivar"] == cv]
        if rows.empty:
            continue
        y_min = rows["y"].min() - 0.5
        y_max = rows["y"].max() + 0.5
        band_color = lighten(cult_colors.get(cv, "0.9"), amount=0.90)
        ax.axhspan(y_min, y_max, facecolor=band_color, alpha=1.0, zorder=0)

    # Reference line + grid
    ax.axvline(0, linestyle="--", color="0.5", linewidth=2.0, zorder=1)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.8, alpha=0.7)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.8, alpha=0.7)

    # CIs + points
    for _, r in d.iterrows():
        col = cult_colors.get(str(r["cultivar"]), "black")
        ls  = treat_linestyle.get(str(r["treatment"]), "solid")
        ax.plot([r["lwr"], r["upr"]], [r["y"], r["y"]],
                color=col, linewidth=2.8, linestyle=ls, zorder=2)
        ax.plot(r["estimate"], r["y"], marker="o", markersize=10,
                color=col, zorder=3)

    # p-values
    def fmt_p(p):
        if pd.isna(p):
            return "p = NA"
        if p < 0.001:
            return "p < 0.001"
        return f"p = {p:.3f}"

    for yi, p in zip(d["y"].values, d["p_adj"].values):
        if pd.notna(p) and p < 0.05:
            ax.text(pad_right, yi, f"{fmt_p(p)}*", va="center", ha="left", color="black")
        else:
            ax.text(pad_right, yi, fmt_p(p), va="center", ha="left", color="black")

    ax.set_ylim(d["y"].min() - 0.5, d["y"].max() + 0.5)

    if yticks:
        ax.set_yticks(d["y"].values)
        ax.set_yticklabels(d["row_label"].values)

        # left vertical group labels (same logic as reference)
        trans = ax.get_yaxis_transform()
        for cv in cult_order:
            rows = d[d["cultivar"] == cv]
            if rows.empty:
                continue
            y_mid = rows["y"].mean()
            label_text = left_label_override.get(cv, cv)
            ax.text(
                -0.2, y_mid, label_text,
                transform=trans, rotation=60,
                va="center", ha="center",
                fontsize=26, linespacing=1.15, zorder=4
            )
    else:
        ax.set_yticks(d["y"].values)
        ax.set_yticklabels("")

    ax.set_xlim(xmin - 0.05 * span, xmax + 0.45 * span)

    ax.set_xlabel("Treatment – Control difference 95% CI (%)")
    ax.set_title(f"{DELTA_TITLE}, LR Treatments vs Control ({season_label})")

    # ---------- grouped legend (one line per family) + treatment legend ----------
    present_vals = list(d["cultivar"].astype(str).unique())

    seen = set()
    legend_groups_in_order = []
    for v in present_vals:
        g = legend_group_map.get(v, v)
        if g not in seen:
            seen.add(g)
            legend_groups_in_order.append(g)

    feat_handles = []
    for g in legend_groups_in_order:
        col = legend_colors.get(g)
        if col is None:
            continue
        feat_handles.append(Line2D([0], [0], color=col, lw=3, label=g))

    present_treat = [t for t in treat_order if t in d["treatment"].astype(str).unique()]
    style_handles = [Line2D([0], [0], color="black", lw=3,
                            linestyle=treat_linestyle[t], label=t)
                     for t in present_treat]

    # # reserve space for legends on the right
    # fig.subplots_adjust(right=0.5)  # <- smaller => more space for legends
    #
    # # Feature legend (top-right outside)
    # if feat_handles:
    #     leg1 = ax.legend(
    #         handles=feat_handles, title="Feature",
    #         loc="upper left",
    #         bbox_to_anchor=(1.02, 1.00),  # x > 1 => outside
    #         borderaxespad=0.0,
    #         frameon=False
    #     )
    #     ax.add_artist(leg1)
    #
    # # Treatment legend (below Feature legend, still outside)
    # if style_handles:
    #     ax.legend(
    #         handles=style_handles, title="Treatment",
    #         loc="upper left",
    #         bbox_to_anchor=(1.02, 0.62),
    #         borderaxespad=0.0,
    #         frameon=False
    #     )

    fig.tight_layout()

    # --- report exact axes size (like reference) ---
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    print(f"Axes size (inches): {bbox.width:.2f} × {bbox.height:.2f}")

    # fig.savefig(outpath, dpi=600)
    plt.show()
    return outpath

# ---------- 4) Make both plots ----------
plot_summer = plot_forest_for_season(df, "summer", "forest_licor_summer.png", right_plot=False)
plot_winter = plot_forest_for_season(df, "winter", "forest_licor_winter.png", right_plot=True)
print("Saved:", plot_summer, plot_winter)
