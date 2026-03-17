import pandas as pd
from config import paths
import numpy as np


# WINTER
def winter(green = True):
    df = pd.read_excel(paths["yield_winter_raw"], sheet_name='Sheet2')
    df.dropna(how='all', inplace=True)
    df.reset_index(drop=True, inplace=True)

    if green:
        # add green fruit
        df_green = pd.read_excel(paths["green_winter"], sheet_name='Sheet2')
            # clean df_green and rename to final column names
        g = df_green.rename(columns={"date": "timestamp",
                                     "plant": "plant_number",
                                     "average": "weight"})

            # ensure integer counts; drop NaNs/non-positive
        g = g.copy()
        g["count"] = pd.to_numeric(g["count"], errors="coerce").fillna(0).astype(int)
        g = g[g["count"] > 0]

            # repeat each row by its 'count'
        repeated = g.loc[g.index.repeat(g["count"]), ["timestamp", "plant_number", "weight"]]

            # append to df
        df = pd.concat([df, repeated], ignore_index=True)

    # add season
    for x in df.index:
        df.loc[x, 'season'] = 'winter'

    # add treatments
    for x in df.index:
        if df.loc[x, "plant_number"] <= 15:
          df.loc[x, "treatment"] = "C"
        elif df.loc[x, "plant_number"] <= 30:
          df.loc[x, "treatment"] = "T1"
        elif df.loc[x, "plant_number"] <= 45:
          df.loc[x, "treatment"] = "T2"
        else:
          df.loc[x, "treatment"] = "T3"

      # add cultivars
    for x in df.index:
        if df.loc[x, "plant_number"] in (1, 2, 3, 4, 5,
                                         16, 17, 18, 19, 20,
                                         31, 32, 33, 34, 35,
                                         46, 47, 48, 49, 50):
          df.loc[x, "cultivar"] = "mohammed"
        elif df.loc[x, "plant_number"] in (6, 7, 8, 9, 10,
                                           21, 22, 23, 24, 25,
                                           36, 37, 38, 39, 40,
                                           51, 52, 53, 54, 55):
          df.loc[x, "cultivar"] = "hahms"
        else:
          df.loc[x, "cultivar"] = "red_robin"

    # ensure date works fine
    df['timestamp'] = pd.to_datetime(df['timestamp'], dayfirst=True)

    # save
    if green:
        df.to_csv(paths['yield_winter_dif'], index=False)
    else:
        df.to_csv(paths['yield_winter_dif_nogreen'], index=False)

def summer(green=True):
    # read df
    df = pd.read_excel(paths["yield_summer_raw"])
    df.dropna(how='all', inplace=True)
    df = df[df['group_of_plants'] != 'Yedidya']
    df.reset_index(drop=True, inplace=True)

    # resolve clusters
    clusters = df[pd.isna(df['cluster count']) == False]
    clusters.reset_index(drop=True, inplace=True)
    df = df[pd.isna(df['cluster count'])]
        # assign clusters weight
    clusters['weight'] = clusters['cluster_weight'].div(clusters['cluster count']).fillna(0)
        # repeat each row by its 'count'
    repeated = clusters.loc[clusters.index.repeat(clusters["cluster count"]), ["timestamp", "group_of_plants", "plant_number", "weight"]]
        # append to df
    df = pd.concat([df, repeated], ignore_index=True)

    if green:
        # add green fruit
        df_green = pd.read_excel(paths["green_summer"])
            # get average weight of fruit per plant
        averages = {}
        for plant in (df['plant_number'].unique()):
            plant_df = df[df['plant_number'] == plant]
            averages[plant] = plant_df['weight'].mean()
            # assign average weights to green fruit
        for x in df_green.index:
            df_green.loc[x, 'weight'] = averages[df_green.loc[x, 'plant_number']]
            #repeat the rows
        repeated = df_green.loc[df_green.index.repeat(df_green["fruit_n"]), ["timestamp", "plant_number", "weight"]]
            # append to df
        df = pd.concat([df, repeated], ignore_index=True)

    # add season
    for x in df.index:
        df.loc[x, 'season'] = 'summer'

    # add treatments
    for x in df.index:
        if df.loc[x, "plant_number"] <= 15:
          df.loc[x, "treatment"] = "C"
        elif df.loc[x, "plant_number"] <= 30:
          df.loc[x, "treatment"] = "T1"
        elif df.loc[x, "plant_number"] <= 45:
          df.loc[x, "treatment"] = "T2"
        else:
          df.loc[x, "treatment"] = "T3"

      # add cultivars
    for x in df.index:
        if df.loc[x, "plant_number"] in (1, 2, 3, 4, 5,
                                         16, 17, 18, 19, 20,
                                         31, 32, 33, 34, 35,
                                         46, 47, 48, 49, 50):
          df.loc[x, "cultivar"] = "mohammed"
        elif df.loc[x, "plant_number"] in (6, 7, 8, 9, 10,
                                           21, 22, 23, 24, 25,
                                           36, 37, 38, 39, 40,
                                           51, 52, 53, 54, 55):
          df.loc[x, "cultivar"] = "hahms"
        else:
          df.loc[x, "cultivar"] = "red_robin"


    df = df[["timestamp", "treatment", "cultivar", "plant_number", "weight", "season"]]

    # save
    if green:
        df.to_csv(paths['yield_summer_dif'], index=False)
    else:
        df.to_csv(paths['yield_summer_dif_nogreen'], index=False)


def divide_data(path):
    df = pd.read_csv(path)



if __name__ == '__main__':
    # winter(green=False)
    # summer(green=False)
    divide_data(paths['yield_winter_dif_nogreen'])