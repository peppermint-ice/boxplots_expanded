# forest_yield_from_csv.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
from config import paths
from palette import CULTIVAR_PALETTES, FIG_COLORS  # ✅ add

CULTIVAR_CANON = {
    "mohammed": "Mohamed",
    "mohamed": "Mohamed",
    "hahms": "Hahms Gelbe",
    "hahms gelbe": "Hahms Gelbe",
    "red robin": "Red Robin",
    "red_robin": "Red Robin",
}

def canon_cultivar_name(cv: str) -> str:
    key = str(cv).strip().lower().replace("_", " ")
    return CULTIVAR_CANON.get(key, str(cv))


# ---------- 1) Read & normalize ----------
plt.rcParams.update({'font.size': 30.645})
plt.rcParams.update({
    # ---- lines ----
    'lines.linewidth': 2.8,
    'lines.markersize': 9,

    # ---- axes ----
    'axes.linewidth': 2.5,      # axis spines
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

CSV_PATH = paths['yield_dunnett']   # <- change if needed
df = pd.read_csv(CSV_PATH)

# Be robust to column naming
cols = {c.lower(): c for c in df.columns}
def pick(*cands):
    for c in cands:
        if c in cols:
            return cols[c]
    raise KeyError(f"Missing any of: {cands}")

season_col = pick("season")
cultivar_col = pick("cultivar", "cv", "variety")
treat_col = pick("treatment", "treat")
est_col = pick("estimate", "est", "coef", "diff", "difference")
lwr_col = pick("lwr", "lower", "lower_ci", "ci_low", "lo", "lower.bound")
upr_col = pick("upr", "upper", "upper_ci", "ci_high", "hi", "upper.bound")
p_col   = pick("p_adj", "p_dunnett", "padj", "p", "pvalue")

df = df.rename(columns={
    season_col: "season",
    cultivar_col: "cultivar",
    treat_col: "treatment",
    est_col: "estimate",
    lwr_col: "lwr",
    upr_col: "upr",
    p_col: "p_adj"
}).copy()

# Normalize labels
def norm_cultivar(s: pd.Series) -> pd.Series:
    raw = s.astype(str).str.strip().str.lower()
    mapping = {
        "hahms": "Hahms Gelbe", "hahms gelbe": "Hahms Gelbe",
        "mohammed": "Mohamed",
        "red_robin": "Red Robin", "red robin": "Red Robin",
    }
    mapped = raw.map(mapping)
    return np.where(mapped.notna(), mapped, s)

df["season"]    = df["season"].astype(str).str.lower().str.strip()
df["treatment"] = df["treatment"].astype(str).str.upper().str.strip()
df["cultivar"]  = norm_cultivar(df["cultivar"])

# Keep only the three treatment contrasts
df = df[df["treatment"].isin(["LR15%", "LR30%", "LR90%"])]

# Order for neat stacking
cult_order  = ["Red Robin", "Hahms Gelbe", "Mohamed"]
treat_order = ["LR15%", "LR30%", "LR90%"]
df["cultivar"]  = pd.Categorical(df["cultivar"], categories=cult_order, ordered=True)
df["treatment"] = pd.Categorical(df["treatment"], categories=treat_order, ordered=True)

# ---------- 2) Aesthetics ----------
cult_line_colors = {
    cv: CULTIVAR_PALETTES[cv][5]
    for cv in ["Mohamed", "Hahms Gelbe", "Red Robin"]
}
cult_line_colors_ONLYSLATE = {
    cv: FIG_COLORS["Slate"][4]
    for cv in ["Mohamed", "Hahms Gelbe", "Red Robin"]
}
treat_linestyle = {"LR15%": "solid", "LR30%": "solid", "LR90%": "solid"}


# ---------- 3) Plot helper ----------
def plot_forest_for_season(dfin: pd.DataFrame, season_name: str, outpath: str, right_plot=False):
    d = dfin[(dfin["season"] == season_name)].sort_values(["cultivar", "treatment"]).copy()
    if d.empty:
        print(f"[skip] No rows for season='{season_name}'")
        return None

    season_label = season_name
    if season_name == "summer":
        season_label = "Exp. #1"
    elif season_name == "winter":
        season_label = "Exp. #2"

    # Build row labels and vertical positions (top→bottom)
    d["row_label"] = d["treatment"].astype(str)
    d["y"] = np.arange(len(d))[::-1]

    # X-range + right padding for p-value text
    xmin = np.nanmin(d["lwr"].values)
    xmax = np.nanmax(d["upr"].values)
    span = xmax - xmin if np.isfinite(xmax - xmin) and (xmax - xmin) > 0 else 1.0

    if right_plot:
        yticks = False
        fig, ax = plt.subplots(figsize=(12, 9))
        pad_right = xmax + 0.18 * span
    else:
        yticks = True
        fig, ax = plt.subplots(figsize=(20.48, 13.165))
        pad_right = xmax + 0.17 * span

    # --- cultivar background blocks (three tinted bands) ---
    for cv in cult_order:
        rows = d[d["cultivar"] == cv]
        if rows.empty:
            continue

        y_min = rows["y"].min() - 0.5
        y_max = rows["y"].max() + 0.5

        # ✅ three tinted stripes using cultivar palette [1], [2], [3]
        shades = CULTIVAR_PALETTES[cv][2:5]  # [1],[2],[3]
        y_edges = np.linspace(y_max, y_min, 4)  # 3 stripes -> 4 edges

        for i, shade in enumerate(shades):
            ax.axhspan(y_edges[i], y_edges[i + 1], facecolor=shade, alpha=1.0, zorder=0)

    # Reference line + grid
    ax.axvline(0, linestyle="--", color="0.5", linewidth=2.0, zorder=1)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.8, alpha=0.7)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.8, alpha=0.7)

    # CI lines (style by treatment) + points (color by cultivar)
    for _, r in d.iterrows():
        cv = canon_cultivar_name(r["cultivar"])
        col = cult_line_colors.get(cv, "black")
        # col = cult_line_colors_ONLYSLATE.get(cv, "black")
        ls  = treat_linestyle.get(str(r["treatment"]), "solid")
        ax.plot([r["lwr"], r["upr"]], [r["y"], r["y"]],
                color=col, linewidth=2.8, linestyle=ls, zorder=2)
        ax.plot(r["estimate"], r["y"], marker="o", markersize=10,
                color=col, zorder=3)

    # p-values (Dunnett adjusted)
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
        # Y axis labels
        ax.set_yticks(d["y"].values)
        ax.set_yticklabels(d["row_label"].values)

        # --- cultivar group labels on the left (vertical) ---
        trans = ax.get_yaxis_transform()  # x in axes coords, y in data coords
        cultivar_label_override = {"Hahms Gelbe": "Hahms\nGelbe"}

        for cv in cult_order:
            rows = d[d["cultivar"] == cv]
            if rows.empty:
                continue
            y_mid = rows["y"].mean()
            label_text = cultivar_label_override.get(cv, cv)

            ax.text(
                -0.13,
                y_mid,
                label_text,
                transform=trans,
                rotation=90,
                va="center",
                ha="center",
                fontsize=30.645,
                linespacing=1.15,
                zorder=4
            )
    else:
        # Y axis labels
        ax.set_yticks(d["y"].values)
        ax.set_yticklabels("")

        ax.set_ylim(d["y"].min() - 0.5, d["y"].max() + 0.5)

    # Expand x-limits for text on the right
    ax.set_xlim(xmin - 0.05 * span, xmax + 0.45 * span)

    ax.set_xlabel("Treatment – Control difference 95% CI (g/plant)")
    # ax.set_title(f"Yield — Treatments vs Control ({season_label})")

    # Legends side-by-side on the right (kept away from p-value text)
    # present_cult = [cv for cv in cult_order if cv in d["cultivar"].astype(str).unique()]
    # cult_handles = [Line2D([0], [0], color=cult_colors[cv], lw=3, label=cv) for cv in present_cult]
    #
    # present_treat = [t for t in treat_order if t in d["treatment"].astype(str).unique()]
    # style_handles = [Line2D([0], [0], color="black", lw=3, linestyle=treat_linestyle[t], label=t)
    #                  for t in present_treat]

    # if cult_handles:
    #     leg1 = ax.legend(
    #         handles=cult_handles, title="Cultivar",
    #         loc="lower right", bbox_to_anchor=(0.75, 0.02),
    #         frameon=False, handlelength=2.5, borderpad=0.2, labelspacing=0.2
    #     )
    #     ax.add_artist(leg1)
    #
    # if style_handles:
    #     ax.legend(
    #         handles=style_handles, title="Treatment",
    #         loc="lower right", bbox_to_anchor=(0.87, 0.02),
    #         frameon=False, handlelength=2.5, borderpad=0.2, labelspacing=0.2
    #     )

    # Layout + save
    fig.tight_layout()
    # --- report exact axes size ---
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    print(f"Axes size (inches): {bbox.width:.2f} × {bbox.height:.2f}")
    fig.savefig(outpath, dpi=100)
    plt.show()
    return outpath

# ---------- 4) Make both plots ----------
plot_summer = plot_forest_for_season(df, "summer", "forest_yield_summer_colored_linestyle_right_tight.png")
plot_winter = plot_forest_for_season(df, "winter", "forest_yield_winter_colored_linestyle_right_tight.png", right_plot=False)
print("Saved:", plot_summer, plot_winter)
