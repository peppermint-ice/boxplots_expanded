import numpy as np
import pandas as pd
from config import paths
import matplotlib.pyplot as plt

def rect(par, rect_params):
    """
    Rectangular hyperbola photosynthesis model.

    Parameters
    ----------
    par : float or array
        Incident PAR (µmol photons m⁻² s⁻¹).
    rect_params : dict
        Dictionary with keys 'alpha', 'Amax', 'Rd'.

    Returns
    -------
    a : float or array
        Net CO₂ assimilation (µmol CO₂ m⁻² s⁻¹).
    """
    alpha = rect_params['alpha']
    Amax = rect_params['Amax']
    Rd = rect_params['Rd']
    a = (alpha * par * Amax) / (alpha * par + Amax) - Rd
    return a


def nrect(par, nr_params):
    """
    Non-rectangular hyperbola photosynthesis model.

    Parameters
    ----------
    par : float or array
        Incident PAR (µmol photons m⁻² s⁻¹).
    nr_params : dict
        Dictionary with keys 'alpha', 'Amax', 'Rd', 'theta'.

    Returns
    -------
    a : float or array
        Net CO₂ assimilation (µmol CO₂ m⁻² s⁻¹).
    """
    alpha = nr_params['alpha']
    Amax = nr_params['Amax']
    Rd = nr_params['Rd']
    theta = nr_params['theta']

    inside = (alpha * par + Amax) ** 2 - 4 * theta * alpha * par * Amax
    inside = np.maximum(inside, 0)  # guard against rounding negatives
    a = ((alpha * par + Amax) - np.sqrt(inside)) / (2 * theta) - Rd
    return a


def expo(par, exp_params):
    """
    Exponential photosynthesis model.

    Parameters
    ----------
    par : float or array
        Incident PAR (µmol photons m⁻² s⁻¹).
    exp_params : dict
        Dictionary with keys 'alpha', 'Amax', 'Rd'.

    Returns
    -------
    a : float or array
        Net CO₂ assimilation (µmol CO₂ m⁻² s⁻¹).
    """
    alpha = exp_params['alpha']
    Amax = exp_params['Amax']
    Rd = exp_params['Rd']

    a = Amax * (1 - np.exp(-alpha * par / Amax)) - Rd
    return a

def inv_nrect(A, nr_params):
    alpha = nr_params['alpha']
    Amax = nr_params['Amax']
    Rd = nr_params['Rd']
    theta = nr_params['theta']

    num = theta*A*A - A*Amax + 2*theta*A*Rd - Amax*Rd + theta*Rd*Rd
    den = alpha * (A - Amax + Rd)
    I = num / den
    # clamp to 0 if negative or if A <= -Rd (physically no positive PAR yields more negative than dark)
    if np.isscalar(I):
        return max(0.0, I)
    I = np.where((A <= -Rd) | (I < 0), 0.0, I)
    return I


def inv_expo(A, exp_params):
    alpha = exp_params['alpha']
    Amax = exp_params['Amax']
    Rd = exp_params['Rd']

    x = 1.0 - (A + Rd)/Amax
    # clamp domain
    x = np.maximum(x, 1e-12)   # avoid log(<=0)
    I = -Amax/alpha * np.log(x)
    if np.isscalar(I):
        return max(0.0, I)
    I = np.where(I < 0, 0.0, I)
    return I


def carbon_gain(A, duration, grams=False):
    """
    Calculates carbon gain in mols or gramms per m2 for set period of time

    Parameters
    :param A: float or array
        Carbon assimilation (µmol CO2 m⁻² s⁻¹).
    :param duration:
        Duration in seconds.

    Returns
    -------
    gain: float or array
        Carbon gain in mols or gramms per m2 for set period of time.
    """

    gain = A * duration / 1000000
    if grams:
        gain *= 12
    return gain

def load_par_with_deltas(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    if "Time" not in df.columns:
        for cand in ["timestamp", "Datetime", "DateTime", "date", "DATE", "time"]:
            if cand in df.columns:
                df = df.rename(columns={cand: "Time"})
                break
    if "PAR" not in df.columns:
        for cand in ["R07-PAR", "PPFD", "I"]:
            if cand in df.columns:
                df = df.rename(columns={cand: "PAR"})
                break
        else:
            for c in df.columns:
                if c != "Time" and pd.api.types.is_numeric_dtype(df[c]):
                    df = df.rename(columns={c: "PAR"})
                    break
    try:
        df["Time"] = pd.to_datetime(df["Time"], format="%d/%m/%Y %H:%M")
    except ValueError:
        # mixed formats / unexpected rows -> let pandas infer, but prefer day-first
        df["Time"] = pd.to_datetime(df["Time"], dayfirst=True, format="mixed", errors="raise")
    df = df.sort_values("Time").reset_index(drop=True)
    df["Delta_seconds"] = df["Time"].diff().dt.total_seconds().fillna(0).astype(int)
    return df[["Time", "PAR", "Delta_seconds"]]

def compute_period_assim(par_df, model_name, model_func, model_params, shares_by_trt, leaf_areas_cm2):
    rows = []
    leaf_areas_m2 = {k: v/10000.0 for k, v in leaf_areas_cm2.items()}
    for trt in ["C", "T1", "T2", "T3"]:
        total_area = leaf_areas_m2[trt]
        area_each = total_area / 3.0
        for pos in ["top", "mid", "bot"]:
            share = shares_by_trt[trt][pos]
            I_pos = par_df["PAR"].values * share
            A_pos = model_func(I_pos, model_params)
            gain_mol = (A_pos * area_each * par_df["Delta_seconds"].values) / 1e6
            rows.append(pd.DataFrame({
                "Time": par_df["Time"].values,
                "treatment": trt,
                "position": pos,
                "model": model_name,
                "PAR_top": par_df["PAR"].values,
                "PAR_pos": I_pos,
                "leaf_area_m2": area_each,
                "A_umol_m2_s": A_pos,
                "Delta_seconds": par_df["Delta_seconds"].values,
                "gain_mol": gain_mol,
                "gain_grams": gain_mol * 12,
                "gain_grams_of_fresh_biomass": gain_mol * 12 / 0.031
            }))
    return pd.concat(rows, ignore_index=True)

if __name__ == "__main__":
    # --- Params & inputs (edit as needed) ---
    nrect_params = {'alpha': 0.045, 'Amax': 20.7, 'Rd': 1.31, 'theta': 0.85}
    expo_params = {'alpha': 0.045, 'Amax': 20.7, 'Rd': 1.31}

    average_as = {
        'C ': {'top': 17.14473133, 'mid': 8.847056972, 'bot': 6.144974026},
        'T1': {'top': 17.14473133, 'mid': 8.834569617, 'bot': 6.246630062},
        'T2': {'top': 17.14473133, 'mid': 8.288487018, 'bot': 7.298647976},
        'T3': {'top': 17.14473133, 'mid': 13.49049598, 'bot': 9.921887747},
    }

    models = {
        'nrect': (inv_nrect, nrect_params),
        'expo': (inv_expo, expo_params),
    }

    leaf_areas = {"C": 3033, "T1": 3033 * 0.9, "T2": 3033 * 0.70, "T3": 3033 * 0.1}

    df = pd.read_csv(paths['par_summer'])

    # --- Compute PAR shares (relative to top = 1.0) and store as DataFrame ---
    rows = []
    for treatment, posA in average_as.items():
        treatment_clean = treatment.strip()
        for model_name, (inv_func, params) in models.items():
            I_top = inv_func(posA['top'], params)
            # guard against divide by zero
            top_share = 1.0 if I_top > 0 else np.nan
            rows.append({'treatment': treatment_clean, 'model': model_name, 'position': 'top', 'par_share': top_share})
            for position in ['mid', 'bot']:
                I_pos = inv_func(posA[position], params)
                share = (I_pos / I_top) if I_top > 0 else np.nan
                rows.append({'treatment': treatment_clean, 'model': model_name, 'position': position,
                             'par_share': float(share)})

    par_shares_df = pd.DataFrame(rows, columns=['treatment', 'model', 'position', 'par_share'])

    # Optional: sort and round for display
    par_shares_df = par_shares_df.sort_values(['treatment', 'model', 'position']).reset_index(drop=True)
    # par_shares_df['par_share'] = par_shares_df['par_share'].round(4)

    # Example: view result
    print(par_shares_df)

    # Build shares dicts per model from the par_shares_df you created above (top = 1.0)
    shares_by_model = {}
    for m in par_shares_df['model'].unique():
        sub = par_shares_df[par_shares_df['model'] == m]
        shares = {}
        for trt in ['C', 'T1', 'T2', 'T3']:
            tmp = sub[sub['treatment'] == trt][['position', 'par_share']]
            shares[trt] = {pos: float(val) for pos, val in zip(tmp['position'], tmp['par_share'])}
        shares_by_model[m] = shares

    # Load PAR with time deltas
    par_df = load_par_with_deltas(paths['par_summer'])

    # Map model names to forward functions and params
    model_funcs = {'nrect': nrect, 'expo': expo}
    model_params = {'nrect': nrect_params, 'expo': expo_params}

    # Compute period-level assimilation for each model using the inferred PAR shares
    period_frames = []
    for m in ['nrect', 'expo']:
        period_frames.append(
            compute_period_assim(
                par_df,
                m,
                model_funcs[m],
                model_params[m],
                shares_by_model[m],
                leaf_areas
            )
        )

    # Concatenate all periods and build a summary over the whole experiment
    period_all = pd.concat(period_frames, ignore_index=True)

    summary = (
        period_all
        .groupby(['treatment', 'position', 'model'])['gain_mol']
        .sum()
        .reset_index()
        .sort_values(['model', 'treatment', 'position'])
    )

    # Optional: peek
    print(period_all.head())
    # print(summary)
    period_all.to_csv('assimilation.csv', index=False)

    # 1) Ensure sorted by time
    period_all = period_all.sort_values("Time").reset_index(drop=True)

    # 2) If you already have gain_grams in period_all, great.
    #    If not, uncomment the next line to create it from gain_mol:
    # period_all["gain_grams"] = period_all["gain_mol"] * 12.0

    # 3) Aggregate to per-plant totals (sum across positions) at each timestamp
    agg = (
        period_all
        .groupby(["model", "treatment", "Time"], as_index=False)["gain_grams_of_fresh_biomass"]
        .sum()
        .sort_values(["model", "treatment", "Time"])
    )

    # 4) Cumulative sum over time, per model × treatment
    agg["cum_grams"] = (
        agg
        .groupby(["model", "treatment"])["gain_grams_of_fresh_biomass"]
        .cumsum()
    )

    # 5) Plot cumulative curves — one figure per model
    models_to_plot = agg["model"].unique().tolist()
    treatments_order = ["C", "T1", "T2", "T3"]

    for m in models_to_plot:
        fig, ax = plt.subplots(figsize=(10, 6))
        sub = agg[agg["model"] == m]
        for trt in treatments_order:
            ss = sub[sub["treatment"] == trt]
            if ss.empty:
                continue
            ax.plot(ss["Time"], ss["cum_grams"]*15, label=trt, linewidth=2)
        ax.set_title(f"Cumulative carbon assimilation (grams of fresh biomass) — {m}", pad=12)
        ax.set_xlabel("Time")
        ax.set_ylabel("Cumulative grams per plant")
        ax.legend(title="Treatment")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        plt.show()

    # ============================
    # UPDATED LINES — append/replace
    # ============================

    # 0) Read yield only to find the first fruit-pick date (left-crop point)
    df_yield = pd.read_csv(paths['yield_summer_dif_nogreen'])
    df_yield['timestamp'] = pd.to_datetime(df_yield['timestamp'], errors='coerce').dt.date
    first_yield_date = df_yield['timestamp'].dropna().min()

    # 1) Build DAILY assimilation (fresh biomass grams) from period_all
    #    Keep ALL days/timestamps >= first_yield_date (don't drop days between picks)
    period_all['date'] = pd.to_datetime(period_all['Time']).dt.date
    daily = (
        period_all
        .groupby(['model', 'treatment', 'date'], observed=True)['gain_grams_of_fresh_biomass']
        .sum()
        .reset_index()
    )

    # Crop only the early part
    daily = daily[daily['date'] >= first_yield_date]

    # 2) Build a full grid of CONTIGUOUS dates × treatments (from first_yield_date onward)
    #    so cumulative starts at 0 on that day and fills missing dates with 0.
    treatments_order = ['C', 'T1', 'T2', 'T3']
    all_dates = sorted(daily['date'].unique().tolist())  # all available dates post-crop
    dates_df = pd.DataFrame({'date': all_dates})
    grid = dates_df.assign(_k=1).merge(
        pd.DataFrame({'treatment': treatments_order, '_k': 1}),
        on='_k'
    ).drop(columns='_k')

    # 3) For each model, create cumulative totals (×15 plants), then plot as a stacked area (C bottom → T3 top)
    models_to_plot = sorted(daily['model'].unique().tolist())
    colors = {'C':'#9ecae1','T1':'#a1d99b','T2':'#fdae6b','T3':'#bcbddc'}

    for m in models_to_plot:
        dsub = daily[daily['model'] == m][['date', 'treatment', 'gain_grams_of_fresh_biomass']]
        dsub = grid.merge(dsub, on=['date', 'treatment'], how='left').fillna({'gain_grams_of_fresh_biomass': 0.0})

        # cumulative by treatment from first_yield_date; multiply by 15 plants to get treatment totals
        dsub = dsub.sort_values(['treatment', 'date'])
        dsub['cum_grams_total'] = (
            dsub.groupby('treatment', observed=True)['gain_grams_of_fresh_biomass']
                .cumsum() * 15.0
        )

        # prepare stacked layers in order C, T1, T2, T3
        xdates = dates_df['date'].tolist()
        layers = []
        layer_colors = []
        labels = []
        for trt in treatments_order:
            s_map = dict(zip(dsub.loc[dsub['treatment'] == trt, 'date'],
                             dsub.loc[dsub['treatment'] == trt, 'cum_grams_total']))
            y = [float(s_map.get(d, 0.0)) for d in xdates]
            layers.append(y)
            layer_colors.append(colors[trt])
            labels.append(trt)

        # Plot (stacked cumulative totals; C bottom → T3 top)
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.stackplot(xdates, *layers, labels=labels, colors=layer_colors)
        ax.set_title(f"Cumulative assimilated fresh biomass (TOTAL, ×15) — {m}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Grams (total per treatment)")
        ax.legend(title="Treatment", loc="upper left")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        plt.show()
