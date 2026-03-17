import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import numpy as np
from config import paths

# Set Global Font Family and Size
FONT_SIZE = 60
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': FONT_SIZE,
    'axes.labelsize': FONT_SIZE,
    'xtick.labelsize': FONT_SIZE,
    'ytick.labelsize': FONT_SIZE,
    'legend.fontsize': FONT_SIZE,
    "axes.linewidth": 5
})

# Load Data
df = pd.read_csv(paths['par'])
max_day = df['Day'].max()

# Date Definitions
start_date_1 = datetime(2023, 3, 15)
start_date_2 = datetime(2023, 9, 6)

def get_month_ticks(start_date, max_days):
    days, labels = [], []
    # Find the 1st of the next month
    curr = datetime(start_date.year, start_date.month, 1) + timedelta(days=32)
    curr = curr.replace(day=1)
    while (curr - start_date).days + 1 <= max_days + 5:
        day_val = (curr - start_date).days + 1
        days.append(day_val)
        labels.append(curr.strftime('%b'))
        # Increment month
        curr = (curr + timedelta(days=32)).replace(day=1)
    return days, labels

d1_ticks, d1_labels = get_month_ticks(start_date_1, max_day)
d2_ticks, d2_labels = get_month_ticks(start_date_2, max_day)

# Plotting
fig, ax1 = plt.subplots(figsize=(42, 28))

# Main Lines
ax1.plot(df['Day'], df['Exp. #1'], color='#e64a19', marker='o', linestyle='-', linewidth=10, markersize=30, label='Exp. #1')
ax1.plot(df['Day'], df['Exp. #2'], color='#4a235a', marker='o', linestyle='-', linewidth=10, markersize=30, label='Exp. #2')

# Axes Configuration
ax1.set_ylabel(r'PAR ($\mu$mol m$^{-2}$ s$^{-1}$)', labelpad=60)
ax1.set_xticks(np.arange(0, max_day + 20, 20))
ax1.set_xlim(0, max_day + 5)
ax1.tick_params(width=5, length=20)

# Exp #1 Date Axis
ax2 = ax1.twiny()
ax2.set_xlim(ax1.get_xlim())
ax2.set_xticks(d1_ticks)
ax2.set_xticklabels(d1_labels)
ax2.tick_params(width=5, length=20)
ax2.xaxis.set_ticks_position('bottom')
ax2.spines['bottom'].set_position(('outward', 180))
ax2.spines['top'].set_visible(False)
ax2.spines['bottom'].set_linewidth(5)

# Exp #2 Date Axis
ax3 = ax1.twiny()
ax3.set_xlim(ax1.get_xlim())
ax3.set_xticks(d2_ticks)
ax3.set_xticklabels(d2_labels)
ax3.tick_params(width=5, length=20)
ax3.xaxis.set_ticks_position('bottom')
ax3.spines['bottom'].set_position(('outward', 360))
ax3.spines['top'].set_visible(False)
ax3.spines['bottom'].set_linewidth(5)

ax1.grid(True, linestyle=':', alpha=0.7, linewidth=5)
ax1.legend(loc='upper right', frameon=True, borderpad=1)
plt.subplots_adjust(bottom=0.3)

plt.savefig('scatterplot_par_dejavu.png', bbox_inches='tight')