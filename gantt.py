import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from fontTools.ttLib.woff2 import bboxFormat
from matplotlib.patches import Patch
from datetime import datetime
import pandas as pd
import matplotlib.ticker as ticker

# Import your palette
from palette import FIG_COLORS


# ---------------------------------------------------------------------
# Single source of truth: figure size -> ONE font size for EVERYTHING
# (copied 1:1 from your chrono_plot script)
# ---------------------------------------------------------------------
REF_H = 28                  # reference figure height (inches)
REF_FIGMA_FONT_PX = 84.33   # desired font shown in Figma when height == REF_H
CSS_DPI = 96                # Figma/CSS convention (96 px per inch)
PT_PER_INCH = 72            # points per inch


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


# --- 1. INPUT DATA ---
DATES = {
    'summer': {
        'experiment': {'start': '15/03/2023', 'end': '02/07/2023'},
        'pruning': {'#1': '05/04/2023', '#2': '27/04/2023', '#3': '05/06/2023'},
        'licor': {'#1': '21/04/2023', '#2': '16/05/2023'},
        'fruit_quality': {'#1': '18/06/2023', '#2': '25/06/2023', '#3': '02/07/2023'},
        'harvesting': {'start': '07/05/2023', 'end': '02/07/2023'}
    },
    'winter': {
        'experiment': {'start': '06/09/2023', 'end': '24/12/2023'},
        'pruning': {'#1': '27/09/2023', '#2': '19/10/2023', '#3': '27/11/2023'},
        'licor': {'#1': '14/10/2023', '#2': '08/11/2023'},
        'harvesting': {'start': '23/10/2023', 'end': '10/12/2023'}
    }
}


# --- 2. HELPERS ---
def parse_date(s: str) -> datetime:
    return datetime.strptime(s, "%d/%m/%Y")


def build_relative_tasks(season_key: str):
    """Calculates task timing relative to the experiment start day (Day 1)."""
    season = DATES[season_key]
    exp_start = parse_date(season['experiment']['start'])
    exp_end = parse_date(season['experiment']['end'])

    def get_day(dt: datetime) -> int:
        return (dt - exp_start).days + 1

    tasks = []
    # Core duration
    tasks.append({'group': 'Experiment', 'start': get_day(exp_start), 'end': get_day(exp_end),
                  'label': f"Experiment (days 1-{get_day(exp_end)})"})

    # Harvest
    h_s = parse_date(season['harvesting']['start'])
    h_e = parse_date(season['harvesting']['end'])
    tasks.append({'group': 'Harvesting', 'start': get_day(h_s), 'end': get_day(h_e),
                  'label': f"Harvesting (days {get_day(h_s)}-{get_day(h_e)})"})

    # Single-day events (Leaf removal, LiCOR, Fruit Sampling)
    for k, dates_dict in [('Pruning', 'pruning'), ('LiCOR', 'licor'), ('Fruit', 'fruit_quality')]:
        if dates_dict in season:
            for key in season[dates_dict]:
                d = parse_date(season[dates_dict][key])
                lbl_map = {'Pruning': 'Leaf removal', 'LiCOR': 'Plant Activity', 'Fruit': 'Fruit Sampling'}
                tasks.append({'group': k, 'start': get_day(d), 'end': get_day(d),
                              'label': f"{lbl_map[k]} {key}: day {get_day(d)}"})

    return tasks, exp_start


# --- 3. PLOTTING FUNCTION (with font-from-figheight logic) ---
def plot_combined_gantt(summer_data, winter_data, s_start, w_start, filename="combined_gantt.png"):
    BAR_HEIGHT = 0.4
    FIG_WIDTH = 40.96

    color_map = {
        'Experiment': FIG_COLORS['Ochre'][2],
        'Harvesting': FIG_COLORS['Teal'][2],
        'Pruning': FIG_COLORS['Indigo'][2],
        'LiCOR': FIG_COLORS['Plum'][2],
        'Fruit': FIG_COLORS['Slate'][2],
    }

    n_s, n_w = len(summer_data), len(winter_data)
    figheight = max(18, 1.4 * (n_s + n_w) + 8)  # your existing logic

    # ✅ compute & apply ONE global font size from FIG HEIGHT (same as chrono_plot)
    font_pt = compute_font_pt_from_figheight(28)
    apply_global_font(font_pt)

    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(FIG_WIDTH, figheight),
        sharex=True,
        gridspec_kw={'height_ratios': [n_s, n_w]}
    )

    def draw_tasks(ax, tasks):
        for i, t in enumerate(tasks):
            color = color_map[t['group']]
            if t['start'] == t['end']:
                ax.scatter(t['start'], i, color=color, s=2000, zorder=3)
            else:
                width = t['end'] - t['start'] + 1
                ax.barh(
                    i, width,
                    left=t['start'],
                    height=BAR_HEIGHT,
                    align='center',
                    color=color,
                    edgecolor='none'
                )

        ax.set_yticks(range(len(tasks)))
        # ✅ no fontsize here: rcParams controls it globally
        ax.set_yticklabels([t['label'] for t in tasks])
        ax.invert_yaxis()
        ax.grid(True, axis='x', linestyle='--', alpha=0.5)

    draw_tasks(ax1, summer_data)
    draw_tasks(ax2, winter_data)

    # --- TOP AXIS: SHARED DAYS ---
    ax1.xaxis.tick_top()
    ax1.xaxis.set_label_position('top')
    # ✅ no fontsize: rcParams
    ax1.set_xlabel('Days since start', labelpad=40)
    ax1.xaxis.set_major_locator(ticker.MultipleLocator(20))
    ax1.tick_params(axis='x', top=True, labeltop=True, length=15, width=2)

    ax2.xaxis.tick_top()
    ax2.tick_params(axis='x', top=True, labeltop=True, length=15, width=2)
    ax2.xaxis.set_major_locator(ticker.MultipleLocator(20))

    # --- SECONDARY AXES: MONTHS ---
    def d2d_s(x):
        return mdates.date2num(s_start) + x - 1

    def date2d_s(x):
        return x - mdates.date2num(s_start) + 1

    secax1 = ax1.secondary_xaxis('bottom', functions=(d2d_s, date2d_s))
    secax1.xaxis.set_major_locator(mdates.MonthLocator())
    secax1.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    secax1.tick_params(axis='x', pad=15)
    secax1.set_xlabel('Month', labelpad=30)

    ax2.tick_params(axis='x', bottom=False, labelbottom=False)

    def d2d_w(x):
        return mdates.date2num(w_start) + x - 1

    def date2d_w(x):
        return x - mdates.date2num(w_start) + 1

    secax2 = ax2.secondary_xaxis('bottom', functions=(d2d_w, date2d_w))
    secax2.xaxis.set_major_locator(mdates.MonthLocator())
    secax2.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    secax2.tick_params(axis='x', pad=15)
    secax2.set_xlabel('Month', labelpad=30)

    # --- LEGEND & SPACING ---
    # legend_elements = [
    #     Patch(
    #         facecolor=color_map[g],
    #         edgecolor='none',
    #         label=('Plant Activity (LiCOR)' if g == 'LiCOR' else
    #                'Fruit Sampling' if g == 'Fruit' else g)
    #     )
    #     for g in ['Experiment', 'Harvesting', 'Pruning', 'LiCOR', 'Fruit']
    # ]
    # ax2.legend(
    #     handles=legend_elements,
    #     loc='upper center',
    #     bbox_to_anchor=(0.5, -0.6),
    #     ncol=3,
    #     frameon=False
    # )

    plt.subplots_adjust(hspace=0.5)

    plt.savefig(filename, bbox_inches='tight')
    plt.show()


# --- 4. EXECUTION ---
if __name__ == "__main__":
    summer_tasks, s_start = build_relative_tasks('summer')
    winter_tasks, w_start = build_relative_tasks('winter')
    plot_combined_gantt(summer_tasks, winter_tasks, s_start, w_start)
