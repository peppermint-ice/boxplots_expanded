import pandas as pd
import numpy as np
from config import paths

CSV_PATH = paths['licor']   # <- change if needed
df = pd.read_csv(CSV_PATH)


# Rename columns to match paper notation
df = df.rename(columns={
    'leaf_position': 'Leaf position',
    'treatment': 'Treatment',
    'season': 'Exp',      # summer / winter
    'Adyn': 'An',
    'Edyn': 'Tr',
    'gsw': 'gs'
})

# Mean ± SD
summary = (
    df
    .groupby(['Leaf position', 'Treatment', 'Exp'])
    .agg(
        An_mean=('An', 'mean'), An_sd=('An', 'std'),
        Tr_mean=('Tr', 'mean'), Tr_sd=('Tr', 'std'),
        gs_mean=('gs', 'mean'), gs_sd=('gs', 'std')
    )
    .reset_index()
)

# Format mean ± SD
for v in ['An', 'Tr']:
    summary[v] = summary.apply(
        lambda x: f"{x[f'{v}_mean']:.1f} ± {x[f'{v}_sd']:.1f}",
        axis=1
    )
for v in ['gs']:
    summary[v] = summary.apply(
        lambda x: f"{x[f'{v}_mean']:.2f} ± {x[f'{v}_sd']:.2f}",
        axis=1
    )
summary = summary[['Leaf position', 'Treatment', 'Exp', 'An', 'Tr', 'gs']]

# Pivot to final paper-style table
final_table = summary.pivot_table(
    index=['Leaf position', 'Treatment'],
    columns='Exp',
    values=['An', 'Tr', 'gs'],
    aggfunc='first'
)

final_table
final_table.to_excel('gas_exchange_mean_sd.xlsx')