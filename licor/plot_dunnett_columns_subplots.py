#!/usr/bin/env python3
"""
Build the 3-column forest-plot figure (Adyn | Edyn | gsw) using a SINGLE Matplotlib
figure with plt.subplots (2 rows × 3 columns). Each variable (column) shares its own
x-scale across its two panels; panels are stacked with no visible border and have
titles above them. No seaborn, no manual colors.

Outputs (PNG + PDF) go to ./forest_plots_subplot/
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------
# Data: hard-coded from the provided table
# ----------------------
ROWS = [
    # Adyn
    ["Adyn_top-middle","T1 - C",-2.133779,2.122566,-1.005283,0.314761,0.642133,-7.147547,2.879989,"Dunnett (HC3)"],
    ["Adyn_top-middle","T2 - C",-1.051173,2.533069,-0.41498,0.678156,0.9589,-7.0346,4.932253,"Dunnett (HC3)"],
    ["Adyn_top-middle","T3 - C",-7.058378,2.801023,-2.519929,0.011738,0.032217,-13.674745,-0.44201,"Dunnett (HC3)"],
    ["Adyn_top-bottom","T1 - C",-1.089801,2.417222,-0.450849,0.652099,0.944967,-6.791739,4.612136,"Dunnett (HC3)"],
    ["Adyn_top-bottom","T2 - C",-4.687217,2.545692,-1.841235,0.065587,0.16325,-10.692199,1.317766,"Dunnett (HC3)"],
    ["Adyn_top-bottom","T3 - C",-2.299609,3.286208,-0.699776,0.484067,0.827117,-10.05138,5.452162,"Dunnett (HC3)"],
    # Edyn
    ["Edyn_top-middle","T1 - C",-0.850569,0.841461,-1.010824,0.317627,0.640433,-2.90919,1.208053,"Dunnett (standard)"],
    ["Edyn_top-middle","T2 - C",0.600682,0.971635,0.618217,0.539619,0.881933,-1.776409,2.977773,"Dunnett (standard)"],
    ["Edyn_top-middle","T3 - C",-2.729637,0.971635,-2.809323,0.007379,0.020367,-5.106729,-0.352546,"Dunnett (standard)"],
    ["Edyn_top-bottom","T1 - C",-0.564443,0.931136,-0.606188,0.547505,0.883867,-2.85106,1.722174,"Dunnett (standard)"],
    ["Edyn_top-bottom","T2 - C",-0.377569,1.075183,-0.351167,0.727139,0.973467,-3.017926,2.262789,"Dunnett (standard)"],
    ["Edyn_top-bottom","T3 - C",-1.518812,1.075183,-1.412607,0.164806,0.375117,-4.15917,1.121545,"Dunnett (standard)"],
    # gsw
    ["gsw_top-middle","T1 - C",-0.101486,0.072383,-1.402079,0.167907,0.385517,-0.278879,0.075906,"Dunnett (standard)"],
    ["gsw_top-middle","T2 - C",0.019839,0.08358,0.237361,0.813479,0.99175,-0.184996,0.224674,"Dunnett (standard)"],
    ["gsw_top-middle","T3 - C",-0.209193,0.08358,-2.502897,0.016105,0.044,-0.414028,-0.004358,"Dunnett (standard)"],
    ["gsw_top-bottom","T1 - C",-0.072311,0.079988,-0.904025,0.370906,0.71115,-0.268282,0.123661,"Dunnett (standard)"],
    ["gsw_top-bottom","T2 - C",-0.044205,0.092362,-0.478609,0.634587,0.937583,-0.270494,0.182083,"Dunnett (standard)"],
    ["gsw_top-bottom","T3 - C",-0.116948,0.092362,-1.266195,0.212106,0.470183,-0.343237,0.10934,"Dunnett (standard)"],
]
COLS = ["metric","contrast","estimate","SE","t_or_z","p_unadjusted","p_adj_Dunnett_maxT",
        "CI_low_95%_single_step","CI_high_95%_single_step","method"]

ORDER = ["T3 - C","T2 - C","T1 - C"]

plt.rcParams.update({'font.size': 20})

def shared_xlim(df, metrics):
    sub = df[df["metric"].isin(metrics)]
    lo = float(sub["CI_low_95%_single_step"].min())
    hi = float(sub["CI_high_95%_single_step"].max())
    m = max(abs(lo), abs(hi))
    pad = 0.05*m
    return (-m - pad, m + pad)

def plot_panel(ax, sub, xlim, title=None, show_xlabel=False):
    sub = sub.copy()
    sub["contrast"] = pd.Categorical(sub["contrast"], categories=ORDER, ordered=True)
    sub.sort_values("contrast", inplace=True)
    y = np.arange(len(sub))

    # CI segments
    for i, row in sub.iterrows():
        ax.plot([row["CI_low_95%_single_step"], row["CI_high_95%_single_step"]], [y[sub.index.get_loc(i)]]*2, lw=2)
    # Points
    ax.scatter(sub["estimate"], y, s=36, zorder=3)
    # Zero line
    ax.axvline(0, linestyle="--", lw=1)

    # Axes and labels
    ax.set_xlim(*xlim)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["contrast"])

    if show_xlabel:
        ax.set_xlabel("Difference vs Control (estimate with single-step 95% CI)")
    else:
        # hide but keep space identical (we'll adjust spacing at fig level)
        ax.set_xticklabels([])

    # p_adj annotation on the right
    xr = ax.get_xlim()
    for j, r in enumerate(sub.itertuples(index=False)):
        ax.text(xr[1] - 0.015*(xr[1]-xr[0]), j, f"p_adj={r.p_adj_Dunnett_maxT:.3f}", va="center", ha="right")

    if title:
        ax.set_title(title, pad=4)

def main():
    df = pd.DataFrame(ROWS, columns=COLS)

    # Set up figure: 2 rows × 3 columns, approx 3600×3600 px (@200 dpi -> 18×18 in)
    dpi = 200
    fig = plt.figure(figsize=(18, 18), dpi=dpi, facecolor="white")
    axs = fig.subplots(nrows=2, ncols=3, squeeze=False)

    # Tight spacing: no vertical gaps between stacked panels in each column
    fig.subplots_adjust(left=0.06, right=0.995, top=0.98, bottom=0.07, wspace=0.14, hspace=0.03)

    # Compute per-column x-limits
    xlim_adyn = shared_xlim(df, ["Adyn_top-middle", "Adyn_top-bottom"])
    xlim_edyn = shared_xlim(df, ["Edyn_top-middle", "Edyn_top-bottom"])
    xlim_gsw  = shared_xlim(df, ["gsw_top-middle",  "gsw_top-bottom"])

    # Left column: Adyn
    sub_top = df[df["metric"] == "Adyn_top-middle"]
    sub_bot = df[df["metric"] == "Adyn_top-bottom"]
    plot_panel(axs[0,0], sub_top, xlim_adyn, title="Adyn – Top–Middle", show_xlabel=False)
    plot_panel(axs[1,0], sub_bot, xlim_adyn, title="Adyn – Top–Bottom", show_xlabel=True)
    # Remove touching spines to avoid a visible border between the two rows
    axs[0,0].spines["bottom"].set_visible(False)
    axs[1,0].spines["top"].set_visible(False)

    # Middle column: Edyn
    sub_top = df[df["metric"] == "Edyn_top-middle"]
    sub_bot = df[df["metric"] == "Edyn_top-bottom"]
    plot_panel(axs[0,1], sub_top, xlim_edyn, title="Edyn – Top–Middle", show_xlabel=False)
    plot_panel(axs[1,1], sub_bot, xlim_edyn, title="Edyn – Top–Bottom", show_xlabel=True)
    axs[0,1].spines["bottom"].set_visible(False)
    axs[1,1].spines["top"].set_visible(False)

    # Right column: gsw
    sub_top = df[df["metric"] == "gsw_top-middle"]
    sub_bot = df[df["metric"] == "gsw_top-bottom"]
    plot_panel(axs[0,2], sub_top, xlim_gsw, title="gsw – Top–Middle", show_xlabel=False)
    plot_panel(axs[1,2], sub_bot, xlim_gsw, title="gsw – Top–Bottom", show_xlabel=True)
    axs[0,2].spines["bottom"].set_visible(False)
    axs[1,2].spines["top"].set_visible(False)

    out_dir = os.path.abspath("../../../Downloads/forest_plots_subplot")
    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, "Adyn_Edyn_gsw_three_columns_subplots.png")
    pdf = os.path.join(out_dir, "Adyn_Edyn_gsw_three_columns_subplots.pdf")
    # fig.savefig(png)
    # fig.savefig(pdf)
    # print(f"Saved:\n  {png}\n  {pdf}")
    plt.show()

if __name__ == "__main__":
    main()
