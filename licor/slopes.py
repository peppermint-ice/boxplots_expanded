import pandas as pd
from config import paths
import numpy as np
import statsmodels.api as sm
from matplotlib import pyplot as plt

def calculate_slope(df, x_col, y_col):
    x = df[x_col].to_numpy()
    y = df[y_col].to_numpy()
    X = sm.add_constant(x, has_constant="add")  # adds the intercept column
    fit = sm.OLS(y, X).fit()

    # params are ordered [const, position]
    intercept, slope = map(float, fit.params)
    (ci_b0_lo, ci_b0_hi), (ci_b1_lo, ci_b1_hi) = fit.conf_int().tolist()

    return {
        "intercept": intercept,
        "slope": slope,
        "intercept_ci95": (ci_b0_lo, ci_b0_hi),
        "slope_ci95": (ci_b1_lo, ci_b1_hi),
        "slope_p_value": float(fit.pvalues[1]),
        "r2": float(fit.rsquared),
        "n": int(fit.nobs),
        "df_error": int(fit.df_resid),
    }


if __name__ == '__main__':
    df = pd.read_csv(paths['licor'])
    df = df[['plant_number', 'treatment', 'measurement', 'leaf_size', 'leaf_position', 'Adyn', 'Edyn', 'gsw', 'season']].copy()
    for x in df.index:
        df.loc[x, 'id'] = f"{str(df.loc[x, 'measurement'])}_{str(df.loc[x, 'plant_number'])}_{str(df.loc[x, 'leaf_size'])[:3]}_{str(df.loc[x, 'season'])[:3]}"
        if df.loc[x, 'leaf_position'] == 'top':
            df.loc[x, 'leaf_position_num'] = 0
        elif df.loc[x, 'leaf_position'] == 'middle':
            df.loc[x, 'leaf_position_num'] = 0.5
        elif df.loc[x, 'leaf_position'] == 'bottom':
            df.loc[x, 'leaf_position_num'] = 1
    rows = []
    for id in df['id'].unique():
        df_current = df[df['id'] == id].reset_index(drop=True)
        df_current = df_current.sort_values('leaf_position_num')
        df_current.reset_index(drop=True, inplace=True)
        # get one scalar per position × metric (mean across any replicates)
        P = df_current.pivot_table(index='leaf_position',
                                   values=['Adyn', 'Edyn', 'gsw'],
                                   aggfunc='mean').reindex(['top', 'middle', 'bottom'])


        def g(pos, col):
            return float(P.loc[pos, col]) if (pos in P.index and not pd.isna(P.loc[pos, col])) else np.nan


        def safe_div(a, b):
            return (a / b) if (pd.notna(a) and pd.notna(b) and b != 0) else np.nan


        rec = {
            'id': id,
            'season': df_current.loc[0, 'season'],
            'treatment': df_current.loc[0, 'treatment'],
            'measurement': df_current.loc[0, 'measurement'],
            'plant_number': df_current.loc[0, 'plant_number'],
            'leaf_size': df_current.loc[0, 'leaf_size'],
            'Adyn_top': df_current.loc[0, 'Adyn'],
            'Edyn_top': df_current.loc[0, 'Edyn'],
            'gsw_top': df_current.loc[0, 'gsw'],
            'Adyn_middle': df_current.loc[1, 'Adyn'],
            'Edyn_middle': df_current.loc[1, 'Edyn'],
            'gsw_middle': df_current.loc[1, 'gsw'],
            'Adyn_bottom': df_current.loc[2, 'Adyn'],
            'Edyn_bottom': df_current.loc[2, 'Edyn'],
            'gsw_bottom': df_current.loc[2, 'gsw'],
        }
        for m in ['Adyn', 'Edyn', 'gsw']:
            top, mid, bot = g('top', m), g('middle', m), g('bottom', m)
            rec[f'{m}_top-bottom'] = top - bot if pd.notna(top) and pd.notna(bot) else np.nan
            rec[f'{m}_top-middle'] = top - mid if pd.notna(top) and pd.notna(mid) else np.nan
            rec[f'{m}_middle-bottom'] = mid - bot if pd.notna(mid) and pd.notna(bot) else np.nan
            rec[f'{m}_top_by_bottom'] = safe_div(top, bot)
            rec[f'{m}_top_by_middle'] = safe_div(top, mid)
            rec[f'{m}_middle_by_bottom'] = safe_div(mid, bot)

        # add slopes for all three metrics
        for m in ['Adyn', 'Edyn', 'gsw']:
            res = calculate_slope(df_current, m, 'leaf_position_num')
            rec.update({f'{m}_{k}': v for k, v in res.items()})

        rows.append(rec)

    df_res = pd.DataFrame(rows)
    for season in df_res['season'].unique():
        df_res_season = df_res[df_res['season'] == season]
        df_res_season.reset_index(drop=True, inplace=True)
        df_res_season.to_csv(f'licor_slopes_{season}.csv', index=False)
    print(df_res.to_string())




