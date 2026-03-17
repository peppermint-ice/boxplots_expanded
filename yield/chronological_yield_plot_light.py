import sys
print("Current Python Paths:", sys.path)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import matplotlib.transforms as mtransforms
from config import paths
import colorsys
from matplotlib.lines import Line2D
import re

from palette import CULTIVAR_PALETTES, FIG_COLORS


# ---------------------------------------------------------------------
# Experiment dates (day 0 reference)
# ---------------------------------------------------------------------
EXPERIMENT_DATES = {
    "summer": {"start": "15/03/2023", "end": "02/07/2023"},
    "winter": {"start": "06/09/2023", "end": "24/12/2023"},
}


# ---------------------------------------------------------------------
# Single source of truth: figure size -> ONE font size for EVERYTHING
# ---------------------------------------------------------------------
REF_H = 28                  # reference figure height (inches)
REF_FIGMA_FONT_PX = 84.33   # desired font shown in Figma when height == REF_H
CSS_DPI = 96                # Figma/CSS convention (96 px per inch)
PT_PER_INCH = 72            # points per inch

TREATMENT_LINE_COLOR = FIG_COLORS['Slate'][4]


def compute_font_pt_from_figheight(fig_h):
    scale = fig_h / REF_H
    target_px = REF_FIGMA_FONT_PX * scale
    return target_px * (PT_PER_INCH / CSS_DPI)


def apply_global_font(font_pt):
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


def build_style(figsize=(42, 28)):
    fig_w, fig_h = figsize
    k = fig_h / REF_H  # height-based scaling

    return {
        "figsize": (fig_w, fig_h),
        "k": k,

        # line widths & ticks scale with height
        "overlay_lw": 1.2 * k * 2,
        "tick_len": 6 * k,

        # layout
        "grid_alpha": 0.3,
    }


# ---------------------------------------------------------------------
# Palette helpers
# ---------------------------------------------------------------------
TREATMENT_ORDER = ['C', 'LR15%', 'LR30%', 'LR90%']
TREATMENT_IDX = {'C': 1, 'LR15%': 2, 'LR30%': 3, 'LR90%': 4}

CULTIVAR_CANON = {
    "mohammed": "Mohamed",
    "mohamed": "Mohamed",
    "hahms": "Hahms Gelbe",
    "hahms gelbe": "Hahms Gelbe",
    "red robin": "Red Robin",
    "red_robin": "Red Robin",
}


def canon_cultivar_name(cv):
    key = str(cv).strip().lower().replace("_", " ")
    return CULTIVAR_CANON.get(key, str(cv))


def fill_color_for(cv_canon, treatment):
    if cv_canon not in CULTIVAR_PALETTES:
        raise KeyError(
            f"CULTIVAR_PALETTES missing cultivar '{cv_canon}'. Available: {list(CULTIVAR_PALETTES.keys())}"
        )
    if treatment not in TREATMENT_IDX:
        raise KeyError(f"Unknown treatment '{treatment}'. Expected: {list(TREATMENT_IDX.keys())}")
    return CULTIVAR_PALETTES[cv_canon][TREATMENT_IDX[treatment]]


# ---------------------------------------------------------------------
# Main plotting function
# ---------------------------------------------------------------------
def chrono_plot(
    df,
    season,
    metric='weight',
    ylimit=None,
    figsize=(42, 28),
    style=None,
    group: str = "treatment",   # ✅ NEW
):
    """
    group:
      - 'treatment' (default): 4 treatment blocks, each filled with 3 cultivars
      - 'cultivar'           : 3 cultivar blocks, each filled with 4 treatments
    """
    if group not in ("treatment", "cultivar"):
        raise ValueError("group must be 'treatment' or 'cultivar'")

    df = df.copy()

    if season not in EXPERIMENT_DATES:
        raise ValueError(f"Unknown season='{season}'. Expected one of: {list(EXPERIMENT_DATES.keys())}")

    if style is None:
        style = build_style(figsize=figsize)

    # ONE font size for all text
    font_pt = compute_font_pt_from_figheight(style["figsize"][1])
    apply_global_font(font_pt)

    # -----------------------------------------------------------------
    # Parse timestamps -> compute day in experiment
    # -----------------------------------------------------------------
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce', dayfirst=True)
    df = df.dropna(subset=['timestamp'])

    start_str = EXPERIMENT_DATES[season]["start"]
    start_date = pd.to_datetime(start_str, dayfirst=True)

    df["date"] = df["timestamp"].dt.normalize()
    df["day"] = (df["date"] - start_date).dt.days

    df = df[df["day"] >= 0]
    df = df.sort_values("day")

    # Required columns
    required = {'day', 'treatment', 'cultivar'}
    if metric in ("weight", "yield"):
        required = required | {'weight'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")

    # Treatment order
    order_t = TREATMENT_ORDER
    df['treatment'] = pd.Categorical(df['treatment'], categories=order_t, ordered=True)

    # ---- aggregate per day × treatment × cultivar ----
    if metric == 'fruit':
        grp = df.groupby(['day', 'treatment', 'cultivar'], observed=True).size()
    else:
        grp = df.groupby(['day', 'treatment', 'cultivar'], observed=True)['weight'].sum()

    wide = grp.unstack(['treatment', 'cultivar'], fill_value=0)
    if wide.columns.nlevels != 2:
        raise ValueError("Unexpected columns shape after unstack; need MultiIndex (treatment, cultivar).")

    cum = wide.cumsum()

    # Canonical cultivar order (your 3 cultivars)
    cultivar_order = ["Mohamed", "Hahms Gelbe", "Red Robin"]

    # Only keep cultivars that actually appear in the data
    present_canon = {canon_cultivar_name(cv) for (t, cv) in cum.columns}
    cultivar_order = [c for c in cultivar_order if c in present_canon]

    # For each canon cultivar, list the raw column cultivar labels that map to it (to be robust)
    canon_to_raw = {}
    for (t, cv) in cum.columns:
        cv_canon = canon_cultivar_name(cv)
        canon_to_raw.setdefault(cv_canon, set()).add(cv)

    # -----------------------------------------------------------------
    # Build stack layers
    # -----------------------------------------------------------------
    layers = []
    fill_colors = []
    items = []  # list of tuples describing each layer for overlay computation

    if group == "treatment":
        # 4 treatment blocks, inside each: cultivars
        for t in order_t:
            # cultivars present for this treatment
            cvs = [cv for (t2, cv) in cum.columns if t2 == t]
            if not cvs:
                continue

            # order cultivars by canonical order
            cvs_sorted = []
            for c_can in cultivar_order:
                for cv_raw in sorted([cv for cv in cvs if canon_cultivar_name(cv) == c_can]):
                    cvs_sorted.append(cv_raw)

            for cv in cvs_sorted:
                cv_canon = canon_cultivar_name(cv)
                y = cum[(t, cv)].values
                layers.append(y)
                fill_colors.append(fill_color_for(cv_canon, t))
                items.append(("treatment", t, cv_canon))

    else:
        # 3 cultivar blocks, inside each: treatments
        for cv_canon in cultivar_order:
            raw_cvs = sorted(list(canon_to_raw.get(cv_canon, [])))
            # choose one representative raw label for indexing (data should usually have 1)
            # but if there are multiple labels mapping to same canon, we will sum them
            for t in order_t:
                # sum over all raw variants of this cultivar within this treatment
                series_list = []
                for cv_raw in raw_cvs:
                    if (t, cv_raw) in cum.columns:
                        series_list.append(cum[(t, cv_raw)])
                if not series_list:
                    continue
                y_series = series_list[0].copy()
                for s in series_list[1:]:
                    y_series = y_series.add(s, fill_value=0)

                layers.append(y_series.values)
                fill_colors.append(fill_color_for(cv_canon, t))
                items.append(("cultivar", cv_canon, t))

    fig, ax = plt.subplots(figsize=style["figsize"])
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.14, top=0.95)

    if layers:
        ax.stackplot(cum.index, *layers, colors=fill_colors)
    else:
        total = (grp.groupby('day').sum()).cumsum()
        ax.plot(total.index, total.values, linewidth=2 * style["k"])
        plt.show()
        return

    # -----------------------------------------------------------------
    # Overlay lines: boundaries between GROUP blocks only
    # -----------------------------------------------------------------
    x = cum.index
    line_color = TREATMENT_LINE_COLOR

    if group == "treatment":
        # Sum cultivars within each treatment -> one curve per treatment
        treat_cum = (cum.T.groupby(level=0).sum().T).reindex(columns=order_t)
        block_tops = treat_cum.cumsum(axis=1)

        for t in order_t:
            if t not in block_tops.columns:
                continue
            ax.plot(x, block_tops[t].values, color=line_color, linestyle='solid', linewidth=style["overlay_lw"])

    else:
        # Sum treatments within each cultivar -> one curve per cultivar block
        # Build cultivar totals robustly (sum across all raw labels that map to same canon)
        cult_totals = {}
        for cv_canon in cultivar_order:
            raw_cvs = list(canon_to_raw.get(cv_canon, []))
            cols = [(t, cv_raw) for t in order_t for cv_raw in raw_cvs if (t, cv_raw) in cum.columns]
            if not cols:
                continue
            cult_totals[cv_canon] = cum[cols].sum(axis=1)

        if cult_totals:
            cult_df = pd.DataFrame(cult_totals)
            cult_df = cult_df.reindex(columns=cultivar_order)
            block_tops = cult_df.cumsum(axis=1)

            for cv_canon in cultivar_order:
                if cv_canon not in block_tops.columns:
                    continue
                ax.plot(x, block_tops[cv_canon].values, color=line_color, linestyle='solid', linewidth=style["overlay_lw"])

    # -----------------------------------------------------------------
    # Y limit
    # -----------------------------------------------------------------
    if ylimit:
        ax.set_ylim([0, ylimit])

    # -----------------------------------------------------------------
    # X-axis
    # -----------------------------------------------------------------
    ax.set_xlabel("Days in experiment")
    ax.set_xlim(40, 115)
    step = 10
    ax.set_xticks(np.arange(50, 116, step))
    ax.tick_params(axis='x', which='major', length=style["tick_len"])

    # Labels (title disabled in your current version)
    if metric == 'fruit':
        ax.set_ylabel("Cumulative fruit count")
    else:
        ax.set_ylabel("Cumulative yield [kg]")

    ax.grid(True, alpha=style["grid_alpha"])
    plt.savefig(f"cumulative {season} {metric} {group}.png")


# ---------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------
if __name__ == "__main__":
    df_w = pd.read_csv(paths['yield_winter_dif_nogreen'])
    df_s = pd.read_csv(paths['yield_summer_dif_nogreen'])

    df_w['weight'] = df_w['weight'] / 1000
    df_s['weight'] = df_s['weight'] / 1000

    STYLE = build_style(figsize=(33, 28))

    # Examples:
    chrono_plot(df_s, "summer", metric='fruit', ylimit=4500, style=STYLE, group="cultivar")
    chrono_plot(df_w, "winter", metric='fruit', ylimit=4500, style=STYLE, group="cultivar")
    chrono_plot(df_s, "summer", metric='yield', ylimit=50.000, style=STYLE, group="cultivar")
    chrono_plot(df_w, "winter", metric='yield', ylimit=50.000, style=STYLE, group="cultivar")

    # Uncomment if you want cultivar-grouped stacks:
    # chrono_plot(df_s, "summer", metric='yield', ylimit=50.000, style=STYLE, group="cultivar")
    # chrono_plot(df_w, "winter", metric='yield', ylimit=50.000, style=STYLE, group="cultivar")
