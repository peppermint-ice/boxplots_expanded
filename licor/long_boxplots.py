# Add thick lines connecting the *medians* across leaf positions (Top→Middle→Bottom) for each treatment,
# using the corresponding treatment colors.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from config import paths

plt.rcParams.update({'font.size': 20})
season = 'winter'
parameter = 'gsw'

if season == 'summer':
    season_n = 'Exp. #1'
elif season == 'winter':
    season_n = 'Exp. #2'

if parameter == 'Edyn':
    title = f"Transpiration in different layers under treatments ({season_n})"
    ylabel = "Transpiration (mmol m-2 s-1)"
elif parameter == 'Adyn':
    title = f"Carbon assimilation in different layers under treatments ({season_n})"
    ylabel = "Carbon assimilation (µmol m-2 s-1)"
elif parameter == 'gsw':
    title = f"Stomatal conductance in different layers under treatments ({season_n})"
    ylabel = "Stomatal conductance (mol m-2 s-1)"

df = pd.read_csv(paths["licor"])
data = df[(df["season"]=="summer")].copy()

leaf_order = ["top", "middle", "bottom"]
treat_order = ["C", "T1", "T2", "T3"]

tab10 = plt.cm.get_cmap("tab10")
leaf_colors = {"top": tab10(0), "middle": tab10(1), "bottom": tab10(2)}
treat_colors = {"C": tab10(3), "T1": tab10(4), "T2": tab10(5), "T3": tab10(6)}

def darker(c, factor=0.55):
    r,g,b,a = c
    return (r*factor, g*factor, b*factor, 1.0)

# Prepare groups
groups = []
meta = []  # (leaf, treatment)
for leaf in leaf_order:
    for tr in treat_order:
        vals = data[(data["leaf_position"]==leaf) & (data["treatment"]==tr)][parameter].dropna().values
        groups.append(vals)
        meta.append((leaf, tr))

# Positions (with gaps between blocks)
positions = []
pos = 1.0
for i in range(len(groups)):
    positions.append(pos)
    if (i+1) % 4 == 0 and (i+1) != len(groups):
        pos += 1.5
    else:
        pos += 1.0

fig, ax = plt.subplots(figsize=(32, 10))
# put grid behind everything
ax.set_axisbelow(True)

# light y-grid (common for boxplots)
ax.grid(True, axis="y", linestyle="--", linewidth=0.8, alpha=0.4)
ax.grid(True, axis="x", linestyle="--", linewidth=0.8, alpha=0.4)
bp = ax.boxplot(groups, positions=positions, widths=0.4, patch_artist=True, showfliers=False, zorder=2)

# Color boxes & medians
for i, patch in enumerate(bp["boxes"]):
    leaf, _ = meta[i]
    base = leaf_colors[leaf]
    patch.set_facecolor((base[0], base[1], base[2], 0.7))
    patch.set_edgecolor("black")
    patch.set_linewidth(1.5)
    med = bp["medians"][i]
    med.set_color(darker(base, 0.55))
    med.set_linewidth(2.2)
    med.set_zorder(3)

for element in ["whiskers", "caps"]:
    for line in bp[element]:
        line.set_linewidth(1.2)
        line.set_color("black")
        line.set_zorder(3)

# Jitter dots after boxes
rng = np.random.default_rng(42)
for xpos, vals, (leaf, tr) in zip(positions, groups, meta):
    if len(vals)==0:
        continue
    jitter = rng.uniform(-0.1, 0.1, size=len(vals))
    ax.scatter(np.full_like(vals, xpos, dtype=float)+jitter, vals, s=50, alpha=0.9,
               color=treat_colors[tr], edgecolors="none", zorder=4)

# --- NEW: Connect medians across leaf positions within each treatment ---
# Compute medians per leaf for each treatment, and connect them using their treatment color.
for j, tr in enumerate(treat_order):
    if j == 0 or j == 3:
        # positions for this treatment within each leaf block
        x_top = positions[0*4 + j]
        x_mid = positions[1*4 + j]
        x_bot = positions[2*4 + j]
        # medians from raw data
        m_top = np.median(data[(data["leaf_position"]=="top") & (data["treatment"]==tr)][parameter].dropna().values)
        m_mid = np.median(data[(data["leaf_position"]=="middle") & (data["treatment"]==tr)][parameter].dropna().values)
        m_bot = np.median(data[(data["leaf_position"]=="bottom") & (data["treatment"]==tr)][parameter].dropna().values)
        xs = [x_top, x_mid, x_bot]
        ys = [m_top, m_mid, m_bot]
        ax.plot(xs, ys, color=treat_colors[tr], linewidth=2, zorder=5)

# Primary x ticks: C, T1, T2, T3 (repeated)
ax.set_xticks(positions)
ax.set_xticklabels([m[1] for m in meta])

# Group labels under ticks
centers = [np.mean(positions[i*4:(i+1)*4]) for i in range(3)]
for c, name in zip(centers, ["Top", "Middle", "Bottom"]):
    ax.text(c, -0.05, name, transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=20)

# Vertical separators
for x in [positions[3]+0.85, positions[7]+0.85]:
    ax.axvline(x=x, ymin=0, ymax=1, linestyle=":", linewidth=1)

# Legends
leaf_handles = [Patch(facecolor=(leaf_colors[lf][0], leaf_colors[lf][1], leaf_colors[lf][2], 0.7),
                      edgecolor="black", label=lf.capitalize(), alpha=0.7) for lf in ["top","middle","bottom"]]
treat_handles = [Line2D([0], [0], marker="o", linestyle="None", markersize=6,
                        color=treat_colors[tr], label=tr) for tr in treat_order]
leg1 = ax.legend(handles=leaf_handles, title="Leaf position", loc="upper right", frameon=True)
ax.add_artist(leg1)
ax.legend(handles=treat_handles, title="Treatment", loc="upper right",
          bbox_to_anchor=(0.93, 1), frameon=True)

ax.set_title(title, pad=12)
ax.set_ylabel(ylabel)
plt.tight_layout()

# out_path = "/mnt/data/adyn_summer_12box_lines_through_medians.png"
# plt.savefig(out_path, dpi=200, bbox_inches="tight")
# out_path
plt.show(dpi=600)