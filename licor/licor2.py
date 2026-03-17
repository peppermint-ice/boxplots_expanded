import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotting_stats as plst
from collections import defaultdict
from config import paths
import os


if __name__ == '__main__':

    season = 'winter'
    parameter = 'Adyn'

    if season == 'winter':
        season_n = 'Exp. #1'
    else:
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
    df = df[(df["season"] == "summer")].copy()

    df = df[df['treatment'] == 'C'].copy()
    print(df.to_string())

    groups = ['leaf_position']
    values = ['Adyn',
              'Edyn',
              'gsw']
    units = {'Adyn': 'µmol m-2 s-1',
              'Edyn': 'mmol m-2 s-1',
              'gsw': 'µmol m-2 s-1'
             }

    # Set font size
    plt.rcParams.update({'font.size': 16})
    sns.set_context("notebook", font_scale=1.5)

    # Create nested dictionaries for all function outputs
    anovas = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    tukeys = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    sign_grs = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    # Run ANOVAs
    for group in groups:
        for value in values:
            print(f"Grouping by {group}, parameter: {value}")
            anovas[group][value], tukeys[group][value], sign_grs[group][value] = plst.anova_and_tukey_stats(
                df,
                value,
                group
            )
            print('next')

    # Plotting
    # Histograms
    for value in values:
        plst.plot_single_histogram(
            df,
            value,
            units[value])

    # Plotting boxplots with Tukey HSD significance annotations
    for group in groups:
        for value in values:
            # Decide hues
            if group == 'treatment':
                hue = 'cultivar'
            else:
                hue = 'treatment'

            plst.plot_single_boxplot_spec(df,
                                          sign_grs[group][value],
                                          x=group,
                                          y=value,
                                          hue=hue,
                                          hue_units=units[value],
                                          y_units=units[value])

    plst.plot_multiple_scatterplots(df,
                                    x='treatment',
                                    y='TSS',
                                    hue='cultivar')