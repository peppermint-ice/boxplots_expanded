import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotting_stats as plst
from collections import defaultdict
from config import paths
import os


if __name__ == '__main__':
    categories = ['treatment']

    file_path = paths['yield_total']
    df = pd.read_csv(file_path)
    # print(df.to_string())
    # df = df[df['season'] == 'summer']
    # df = df[df['treatment'] == 'C']

    exps = ['summer', 'winter']
    groups = ['treatment']
    # values = ['yield_per_plant']
    # units = {'yield_per_plant': 'g plant$^{–1}$'}
    values = ['number_of_fruits_per_plant']
    units = {'number_of_fruits_per_plant': 'fruits plant$^{–1}$'}

    # Set font size
    sns.set_context("notebook", font_scale=1.8)

    # Set Global Font and Grid defaults
    plt.rcParams.update({
        'font.size': 32,
        'axes.grid': False,  # Turn off grid
        'grid.alpha': 0,  # Ensure grid is transparent if it appears
        'axes.titlepad': 0  # Minimize space for the missing title
    })

    # Create nested dictionaries for all function outputs
    anovas = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    tukeys = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    sign_grs = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    # # Run ANOVAs
    # for exp in exps:
    #     for group in groups:
    #         for value in values:
    #             print(f"Exp: {exp}, grouping by {group}, parameter: {value}")
    #             anovas[exp][group][value], tukeys[exp][group][value], sign_grs[exp][group][value] = plst.anova_and_tukey_stats(
    #                 df[df['season'] == exp],
    #                 value,
    #                 group
    #             )
    #             print('next')
    # for group in groups:
    #     for value in values:
    #         print(f"All data, grouping by {group}, parameter: {value}")
    #         anovas['all'][group][value], tukeys['all'][group][value], sign_grs['all'][group][value] = plst.anova_and_tukey_stats(
    #             df,
    #             value,
    #             group
    #         )
    #         print('next')

    # Plotting
    # Paired histograms
    for value in values:
        plst.plot_overlaid_histograms(
            df[df['season'] == 'summer'],
            df[df['season'] == 'winter'],
            value,
            units[value],
            bins=20,
            # savefig=True,
            # filepath='hist.png'
        )



    # Plotting paired boxplots with Tukey HSD significance annotations
    for group in groups:
        for value in values:
            # Decide hues
            if group == 'treatment':
                hue = 'cultivar'
            else:
                hue = 'treatment'

            # plst.plot_boxplot_pairs_spec(df[df['season'] == 'summer'],
            #                         df[df['season'] == 'winter'],
            #                         sign_grs['summer'][group][value],
            #                         sign_grs['winter'][group][value],
            #                         x=group,
            #                         y=value,
            #                         y_units='g/plant',
            #                         hue=hue)

    #         plst.plot_single_boxplot(df,
    #                                  sign_grs['all'][group][value],
    #                                  x=group,
    #                                  y=value,
    #                                  hue=hue)
    #
    #
            # plst.plot_scatter_with_quartiles(df[df['season'] == 'summer'],
            #                         df[df['season'] == 'winter'],
            #                         sign_grs['summer'][group][value],
            #                         sign_grs['winter'][group][value],
            #                         x=group,
            #                         y=value)
    #
    # plst.plot_multiple_scatterplots(df,
    #                                 x='treatment',
    #                                 y='yield_per_plant',
    #                                 hue='cultivar',
    #                                 y_units='g / plant')