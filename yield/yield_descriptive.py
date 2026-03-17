import pandas as pd
import numpy as np
from config import paths

CSV_PATH = paths['yield_total']   # <- change if needed
df = pd.read_csv(CSV_PATH)


# Season control
seasons = ['summer', 'winter']

# List of variables
items = ["number_of_fruits_per_plant", "yield_per_plant"]

for season in seasons:
    df_current = df[df['season'] == season]
    df_current.reset_index(drop=True, inplace=True)
    for item in items:
        summary = (
            df_current
            .groupby('cultivar')[item]
            .agg(['mean', 'std'])
        )
        print(season, item)
        print(summary)




# print(df.to_string())