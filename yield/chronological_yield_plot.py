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


def compute_font_pt_from_figheight(fig_h):
    """
    For SVG->Figma workflow:
      Figma interprets pt with 96dpi CSS convention,
      so px = pt * 96/72  =>  pt = px * 72/96
    We scale the desired px linearly with figure height.
    """
    scale = fig_h / REF_H
    target_px = REF_FIGMA_FONT_PX * scale
    return target_px * (PT_PER_INCH / CSS_DPI)


def apply_global_font(font_pt):
    """
    Force ONE font size everywhere (axes, ticks, legends, titles, text).
    """
    plt.rcParams.update({
        "font.size": font_pt,

        "axes.titlesize": font_pt,
        "axes.labelsize": font_pt,

        "xtick.labelsize": font_pt,
        "ytick.labelsize": font_pt,

        "legend.fontsize": font_pt,
        "legend.title_fontsize": font_pt,

        # keep mathtext from changing the apparent size unexpectedly
        "mathtext.default": "regular",
    })


def build_style(figsize=(42, 28)):
    """
    Fonts are NOT here (they are computed once from figsize[1]).
    Only non-text geometry scales with figure height.
    """
    fig_w, fig_h = figsize
    k = fig_h / REF_H  # height-based scaling

    return {
        "figsize": (fig_w, fig_h),
        "k": k,

        # line widths & ticks scale with height
        "overlay_lw": 1.2 * k,
        "legend_treat_lw": 6.0 * k,
        "legend_style_lw": 1.8 * k,
        "brace_lw": 1.0 * k,
        "tick_len": 6 * k,

        # layout
        "grid_alpha": 0.3,

        # bracket geometry in axes units (never scaled)
        "brace_gap_axes": 0.01,
        "brace_x_axes": 0.97,
        "text_pad": -0.002,
        "label_x_offset": 0.03,
    }


# ---------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------
def _shades(base_color, n, lo=0.95, hi=0.45):
    base = to_rgb(base_color)
    ws = [lo + (hi - lo) * (i / max(1, n - 1)) for i in range(n)]
    return [tuple((1 - w) + w * c for c in base) for w in ws]


def _vivid(color, sat_factor=1.8, val_factor=0.85):
    r, g, b = to_rgb(color)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    s = min(1.0, s * sat_factor)
    v = min(1.0, v * val_factor)
    return colorsys.hsv_to_rgb(h, s, v)


def _draw_square_brace(ax, y0, y1, *, x_axes=1.03, leg_axes=0.01, gap_axes=0.01,
                       color='black', lw=2.0, face='left'):
    """
    Draw a single square bracket at x_axes in axes coords, spanning y0..y1 in data coords.
    - gap_axes: constant vertical gap (in axes fraction) shared between adjacent brackets
                (we shrink each bracket by gap/2 at top & bottom)
    - leg_axes: horizontal leg length for the bracket (in axes fraction)
    - face: 'left' (open toward plot, like ']') or 'right' (open away, like '[')
    """
    ymin, ymax = ax.get_ylim()
    pad_data = gap_axes * (ymax - ymin)
    y0p = y0 + pad_data / 2.0
    y1p = y1 - pad_data / 2.0
    if y1p < y0p:
        mid = (y0 + y1) / 2.0
        y0p = y1p = mid

    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)

    ax.plot([x_axes, x_axes], [y0p, y1p], transform=trans, color=color, lw=lw, clip_on=False)

    sgn = -1 if face == 'left' else +1
    ax.plot([x_axes, x_axes + sgn * leg_axes], [y0p, y0p], transform=trans, color=color, lw=lw, clip_on=False)
    ax.plot([x_axes, x_axes + sgn * leg_axes], [y1p, y1p], transform=trans, color=color, lw=lw, clip_on=False)


# ---------------------------------------------------------------------
# Main plotting function
# ---------------------------------------------------------------------
def chrono_plot(df, season, metric='weight', ylimit=None, figsize=(42, 28), style=None):
    df = df.copy()

    if season not in EXPERIMENT_DATES:
        raise ValueError(f"Unknown season='{season}'. Expected one of: {list(EXPERIMENT_DATES.keys())}")

    if style is None:
        style = build_style(figsize=figsize)

    # Compute ONE font size and apply to ALL text (axes, ticks, legend, titles, text)
    font_pt = compute_font_pt_from_figheight(style["figsize"][1])
    apply_global_font(font_pt)

    name_map = {
        'mohammed': 'Mohammed',
        'hahms': 'Hahms Gelbe',
        'red_robin': 'Red Robin',
    }

    def display_cv(cv):
        return name_map.get(str(cv).strip().lower(), str(cv))

    # -----------------------------------------------------------------
    # Parse timestamps -> compute day in experiment
    # -----------------------------------------------------------------
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce', dayfirst=True)
    df = df.dropna(subset=['timestamp'])

    start_str = EXPERIMENT_DATES[season]["start"]
    start_date = pd.to_datetime(start_str, dayfirst=True)

    df["date"] = df["timestamp"].dt.normalize()
    df["day"] = (df["date"] - start_date).dt.days

    # Safety: remove anything before experiment start
    df = df[df["day"] >= 0]

    # Sort by day for plotting
    df = df.sort_values("day")

    # Required columns
    required = {'day', 'treatment', 'cultivar'}
    if metric in ("weight", "yield"):
        required = required | {'weight'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")

    # Treatment order
    order = ['C', 'LR15%', 'LR30%', 'LR90%']
    df['treatment'] = pd.Categorical(df['treatment'], categories=order, ordered=True)

    # ---- aggregate per day × treatment × cultivar ----
    if metric == 'fruit':
        grp = df.groupby(['day', 'treatment', 'cultivar'], observed=True).size()
    else:
        grp = df.groupby(['day', 'treatment', 'cultivar'], observed=True)['weight'].sum()

    wide = grp.unstack(['treatment', 'cultivar'], fill_value=0)
    if wide.columns.nlevels != 2:
        raise ValueError("Unexpected columns shape after unstack; need MultiIndex (treatment, cultivar).")

    # cumulative over time
    cum = wide.cumsum()

    base_colors = {'C': '#9ecae1', 'LR15%': '#a1d99b', 'LR30%': '#fdae6b', 'LR90%': '#bcbddc'}

    # --- treatment (color) legend ---
    treatment_handles = [
        Line2D([0], [0],
               color=_vivid(base_colors[t]),
               linewidth=style["legend_treat_lw"],
               label=t)
        for t in order if t in base_colors
    ]

    layers, labels, colors, items = [], [], [], []
    for t in order:
        cvs = [cv for (t2, cv) in cum.columns if t2 == t]
        if not cvs:
            continue

        cultivar_order = ["mohammed", "hahms", "red robin"]
        cvs_sorted = [cv for cv in cultivar_order if cv in cvs] + \
                     [cv for cv in sorted(cvs) if cv not in cultivar_order]
        shade_list = _shades(base_colors[t], len(cvs_sorted))

        for cv, col in zip(cvs_sorted, shade_list):
            layers.append(cum[(t, cv)].values)
            labels.append(f"{t} – {cv}")
            colors.append(col)
            items.append((t, cv))

    fig, ax = plt.subplots(figsize=style["figsize"])

    if layers:
        ax.stackplot(cum.index, *layers, labels=labels, colors=colors)
    else:
        total = (grp.groupby('day').sum()).cumsum()
        ax.plot(total.index, total.values, linewidth=2 * style["k"])
        plt.show()
        return

    # --- brackets & labels on right ---
    final_by_treat = cum.iloc[-1].groupby(level=0, observed=False).sum()
    bounds, base = [], 0.0
    for t in order:
        h = float(final_by_treat.get(t, 0.0))
        if h > 0:
            bounds.append((t, base, base + h))
            base += h

    for t, y0, y1 in bounds:
        _draw_square_brace(
            ax, y0, y1,
            x_axes=style["brace_x_axes"],
            gap_axes=style["brace_gap_axes"],
            color="black",
            lw=style["brace_lw"]
        )

    x_brace = style["brace_x_axes"]
    text_pad = style["text_pad"]
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)

    # No fontsize overrides -> uses global font
    for t, y0, y1 in bounds:
        ax.text(
            x_brace + text_pad,
            0.5 * (y0 + y1),
            t,
            transform=trans,
            va='center',
            ha='left',
            color='k',
            rotation=270
        )

    label_x = x_brace + style["label_x_offset"] - 2 * text_pad
    ax.text(
        label_x,
        0.5,
        "Treatment",
        transform=ax.transAxes,
        rotation=270,
        va='center',
        ha='left',
        color='k'
    )

    # --- overlay lines (colored by treatment, linestyle by cultivar) ---
    tops = np.cumsum(np.vstack(layers), axis=0)
    linestyle_map = {'mohammed': 'dotted', 'hahms': 'dashed', 'red robin': 'solid'}
    vivid = {t: _vivid(base_colors[t]) for t in base_colors}
    x = cum.index

    for i, (t, cv) in enumerate(items):
        key = str(cv).strip().lower()
        ax.plot(
            x, tops[i],
            color=vivid[t],
            linestyle=linestyle_map.get(key, 'solid'),
            linewidth=style["overlay_lw"]
        )

    if ylimit:
        ax.set_ylim([0, ylimit])

    # --- line-style legend (cultivar) ---
    present_cultivars = []
    for _, cv in items:
        if cv not in present_cultivars:
            present_cultivars.append(cv)

    style_handles = [
        Line2D(
            [0], [0],
            color='black',
            linestyle=linestyle_map.get(str(cv).strip().lower(), 'solid'),
            linewidth=style["legend_style_lw"],
            label=display_cv(cv)
        )
        for cv in present_cultivars
    ]

    # style_legend = ax.legend(
    #     handles=style_handles,
    #     title="Cultivar",
    #     loc="upper left",
    #     frameon=True
    # )
    # ax.add_artist(style_legend)

    # --- treatment legend ---
    # treat_legend = ax.legend(
    #     handles=treatment_handles,
    #     title="Treatment",
    #     loc="upper left",
    #     bbox_to_anchor=(0.0, 0.6),
    #     frameon=True
    # )
    # ax.add_artist(treat_legend)

    # -----------------------------------------------------------------
    # X-axis: Days in experiment
    # -----------------------------------------------------------------
    ax.set_xlabel("Days in experiment")

    # As requested earlier: exactly [0, 115]
    ax.set_xlim(40, 115)
    step = 10
    ax.set_xticks(np.arange(50, 116, step))
    ax.tick_params(axis='x', which='major', length=style["tick_len"])

    # Labels + title (inherits global font)
    if metric == 'fruit':
        ax.set_ylabel("Cumulative fruit count")
        title = "Cumulative fruit count by treatment and cultivar"
    else:
        ax.set_ylabel("Cumulative yield [kg]")
        title = "Cumulative yield by treatment and cultivar"

    if season == 'summer':
        title += ', Exp. #1'
    elif season == 'winter':
        title += ', Exp. #2'

    # ax.set_title(title)

    ax.grid(True, alpha=style["grid_alpha"])
    plt.tight_layout()
    plt.show(bbox_inches='tight')


# ---------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------
if __name__ == "__main__":
    df_w = pd.read_csv(paths['yield_winter_dif_nogreen'])
    df_s = pd.read_csv(paths['yield_summer_dif_nogreen'])

    df_w['weight'] = df_w['weight'] / 1000
    df_s['weight'] = df_s['weight'] / 1000

    STYLE = build_style(figsize=(33, 28))

    # chrono_plot(df_s, "summer", metric='fruit', ylimit=4500, style=STYLE)
    # chrono_plot(df_w, "winter", metric='fruit', ylimit=4500, style=STYLE)
    # chrono_plot(df_s, "summer", metric='yield', ylimit=50.000, style=STYLE)
    chrono_plot(df_w, "winter", metric='yield', ylimit=50.000, style=STYLE)
