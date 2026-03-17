import matplotlib.pyplot as plt
import matplotlib.patches as patches

# --- 1. DEFINE PALETTES ---

# Cultivar Palettes: [L0, L0.5, L1, L2, L3]
CULTIVAR_PALETTES = {

    'Red Robin': [
        '#FFD3D3',
        '#FFBABA',
        '#FF8F8F',
        '#FF4C4C',
        '#E92525',
        '#690000'   # VERY dark wine red
    ],

    'Mohamed': [
        '#FFF3F0',
        '#F8C6B9',
        '#F29B85',
        '#EB6E55',
        '#D84315',
        '#691900'   # very dark burnt coral
    ],

    'Hahms Gelbe': [
        '#FFFDE7',
        '#FEEDB8',
        '#FDDE8A',
        '#FCCF5B',
        '#FBC02D',
        '#6B4E00'   # deep amber brown
    ]
}

# Figure Category Palettes: [L0, L0.5, L1, L2, L3]
FIG_COLORS = {
    'Teal':     ['#E8F8F5', '#B1D2CC', '#7BADA3', '#44877A', '#0E6251'],
    'Indigo':   ['#EBF5FB', '#B7CBD8', '#83A2B6', '#4F7894', '#1B4F72'],
    'Ochre':    ['#F9F7E8', '#DAD6B4', '#BBB681', '#9C954E', '#7D751B'],
    'Plum':     ['#F5EEF8', '#CABBD0', '#9F88A9', '#745581', '#4A235A'],
    'Slate':    ['#F4F6F7', '#BDC2C5', '#878E94', '#515A62', '#1B2631'],
    'Coral':    ['#FFF1EE', '#F8C7B8', '#F29D83', '#EC734E', '#E64A19']
}


# --- 2. VISUALIZATION CODE ---

def draw_linear_palettes():
    fig, axes = plt.subplots(2, 1, figsize=(32, 28), gridspec_kw={'height_ratios': [3, 6]})

    def plot_group(ax, data, title, ylim_max):
        ax.set_title(title, pad=35, fontsize=48, color='#1B2631')
        for i, (name, shades) in enumerate(data.items()):
            for j, color in enumerate(shades):
                rect = patches.FancyBboxPatch((j, i), 0.9, 0.85,
                                              boxstyle="round,pad=0.02",
                                              color=color, ec='none')
                ax.add_patch(rect)

                # Dynamic contrast check (dark text for lighter shades)
                # Level 0, 0.5, and 1 are usually light enough for dark text
                txt_col = 'white' if j >= 3 and name != 'Hahms Gelbe' else '#1B2631'

                ax.text(j + 0.45, i + 0.42, color, ha='center', va='center',
                        color=txt_col, fontsize=32)

            ax.text(-0.15, i + 0.42, name, ha='right', va='center',
                    fontsize=32, color='#1B2631')

        ax.set_xlim(-1, 6)
        ax.set_ylim(-0.5, ylim_max)
        ax.axis('off')

    plot_group(axes[0], CULTIVAR_PALETTES, "Cultivar 5-Step (Linear Interpolation)", 3)
    plot_group(axes[1], FIG_COLORS, "Figure Category 5-Step (Linear Interpolation)", 6)

    # Footnotes
    levels = ['Control', 'Soft Tint', 'Level 1 (15%)', 'Level 2 (30%)', 'Level 3 (90%)']
    for j, label in enumerate(levels):
        axes[1].text(j + 0.45, -0.6, label, ha='center', fontsize=32)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    draw_linear_palettes()