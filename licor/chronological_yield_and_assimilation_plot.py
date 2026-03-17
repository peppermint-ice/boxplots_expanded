import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import matplotlib.dates as mdates
import matplotlib.transforms as mtransforms
from config import paths
import colorsys
from matplotlib.lines import Line2D

def _shades(base_color, n, lo=0.95, hi=0.45):
    base = to_rgb(base_color)
    ws = [lo + (hi - lo) * (i / max(1, n-1)) for i in range(n)]
    return [tuple((1 - w) + w * c for c in base) for w in ws]


def _vivid(color, sat_factor=1.8, val_factor=0.85):
    r, g, b = to_rgb(color)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    s = min(1.0, s * sat_factor)
    v = min(1.0, v * val_factor)
    return colorsys.hsv_to_rgb(h, s, v)


def _draw_square_brace(ax, y0, y1, *, x_axes=1.03, leg_axes=0.01, gap_axes=0.01,
                       color='black', lw=2.0, face='left'):
    """
    Draw a single square bracket at x_axes in axes coords, spanning y0..y1 in data coords.
    - gap_axes: constant vertical gap (in axes fraction) shared between adjacent brackets
                (we shrink each bracket by gap/2 at top & bottom)
    - leg_axes: horizontal leg length for the bracket (in axes fraction)
    - face: 'left' (open toward plot, like ']') or 'right' (open away, like '[')
    """
    # convert the gap from axes fraction to data units
    ymin, ymax = ax.get_ylim()
    pad_data = gap_axes * (ymax - ymin)   # same for all brackets
    y0p = y0 + pad_data/2.0
    y1p = y1 - pad_data/2.0
    if y1p < y0p:  # very thin segment: collapse to midpoint
        mid = (y0 + y1)/2.0
        y0p = y1p = mid

    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)

    # vertical line
    ax.plot([x_axes, x_axes], [y0p, y1p], transform=trans, color=color, lw=lw, clip_on=False)

    # short horizontal legs
    sgn = -1 if face == 'left' else +1
    ax.plot([x_axes, x_axes + sgn*leg_axes], [y0p, y0p], transform=trans, color=color, lw=lw, clip_on=False)
    ax.plot([x_axes, x_axes + sgn*leg_axes], [y1p, y1p], transform=trans, color=color, lw=lw, clip_on=False)


def prepare_assim_daily(period_all, carbon_frac=0.031):
    """
    Build per-day cumulative *fresh biomass* (grams) per treatment from period_all.
    Uses gain_mol if present (converts to fresh grams via 12/carbon_frac),
    otherwise uses gain_grams_of_fresh_biomass directly if you already computed it.
    """
    df = period_all.copy()
    df['date'] = pd.to_datetime(df['Time']).dt.date

    if 'gain_grams_of_fresh_biomass' in df.columns and 'gain_mol' not in df.columns:
        daily = (df.groupby(['date', 'treatment'], observed=True)['gain_grams_of_fresh_biomass']
                   .sum().reset_index())
        daily.rename(columns={'gain_grams_of_fresh_biomass': 'fresh_g'}, inplace=True)
    else:
        # compute from CO2 mol if available (preferred: consistent conversion)
        if 'gain_mol' not in df.columns:
            raise ValueError("period_all must contain gain_mol or gain_grams_of_fresh_biomass.")
        daily = (df.groupby(['date', 'treatment'], observed=True)['gain_mol']
                   .sum().reset_index())
        # grams of fresh biomass = grams C / carbon_frac = (mol CO2 * 12) / carbon_frac
        daily['fresh_g'] = daily['gain_mol'] * 12.0 / carbon_frac

    daily = daily.sort_values(['treatment', 'date'])
    daily['cum_fresh_g'] = daily.groupby('treatment', observed=True)['fresh_g'].cumsum()
    return daily


def chrono_plot(df, season, metric='weight', assim_daily=None):
    df = df.copy()

    name_map = {
        'mohammed': 'Mohammed',
        'hahms': 'Hahms Gelbe',
        'red_robin': 'Red Robin',
    }
    def display_cv(cv):
        return name_map.get(str(cv).strip().lower(), str(cv))

    # Parse → date-only → sort
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce').dt.date
    df = df.dropna(subset=['timestamp']).sort_values('timestamp')

    # Required columns
    required = {'timestamp', 'treatment', 'cultivar'}
    if metric == 'weight':
        required = required | {'weight'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")

    # Treatment order
    order = ['C', 'T1', 'T2', 'T3']
    df['treatment'] = pd.Categorical(df['treatment'], categories=order, ordered=True)

    # ---- aggregate per day × treatment × cultivar ----
    if metric == 'fruit':
        # count fruits (number of rows)
        grp = df.groupby(['timestamp', 'treatment', 'cultivar'], observed=True).size()
    else:
        # sum weights (grams)
        grp = df.groupby(['timestamp', 'treatment', 'cultivar'], observed=True)['weight'].sum()

    wide = grp.unstack(['treatment', 'cultivar'], fill_value=0)
    if wide.columns.nlevels != 2:
        raise ValueError("Unexpected columns shape after unstack; need MultiIndex (treatment, cultivar).")

    # cumulative over time
    cum = wide.cumsum()

    # fills
    base_colors = {'C':'#9ecae1','T1':'#a1d99b','T2':'#fdae6b','T3':'#bcbddc'}

    layers, labels, colors, items = [], [], [], []
    for t in order:
        cvs = [cv for (t2, cv) in cum.columns if t2 == t]
        if not cvs:
            continue
        cultivar_order = ["mohammed", "hahms", "red robin"]
        cvs_sorted = [cv for cv in cultivar_order if cv in cvs] + [cv for cv in sorted(cvs) if cv not in cultivar_order]
        shade_list = _shades(base_colors[t], len(cvs_sorted))
        for cv, col in zip(cvs_sorted, shade_list):
            layers.append(cum[(t, cv)].values)
            labels.append(f"{t} – {cv}")
            colors.append(col)
            items.append((t, cv))

    fig, ax = plt.subplots(figsize=(12, 6))
    if layers:
        ax.stackplot(cum.index, *layers, labels=labels, colors=colors)
    else:
        total = (grp.groupby('timestamp').sum()).cumsum()
        ax.plot(total.index, total.values, linewidth=2)
        plt.show(); return

    # --- brackets & labels on right (unchanged) ---
    final_by_treat = cum.iloc[-1].groupby(level=0, observed=False).sum()
    bounds, base = [], 0.0
    for t in order:
        h = float(final_by_treat.get(t, 0.0))
        if h > 0:
            bounds.append((t, base, base + h))
            base += h

    ax = plt.gca()
    for t, y0, y1 in bounds:
        _draw_square_brace(ax, y0, y1, x_axes=0.97, gap_axes=0.01, color="black", lw=1)

    x_brace = 0.97
    text_pad = 0.01
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for t, y0, y1 in bounds:
        ax.text(x_brace + text_pad, 0.5*(y0+y1), t, transform=trans,
                va='center', ha='left', fontsize=11, color='k')

    label_x = x_brace + 0.02 + 2*text_pad
    ax.text(label_x, 0.5, "Treatment", transform=ax.transAxes,
            rotation=270, va='center', ha='left', fontsize=12, color='k')

    # --- overlay lines (colored by treatment, linestyle by cultivar) ---
    tops = np.cumsum(np.vstack(layers), axis=0)
    linestyle_map = {'mohammed':'dotted','hahms':'dashed','red robin':'solid'}
    vivid = {t: _vivid(base_colors[t]) for t in base_colors}
    x = cum.index
    for i, (t, cv) in enumerate(items):
        key = str(cv).strip().lower()
        ax.plot(x, tops[i], color=vivid[t],
                linestyle=linestyle_map.get(key, 'solid'), linewidth=1.2)



    # line-style legend
    present_cultivars = []
    for _, cv in items:
        if cv not in present_cultivars:
            present_cultivars.append(cv)
    style_handles = [
        Line2D([0],[0], color='black',
               linestyle=linestyle_map.get(str(cv).strip().lower(), 'solid'),
               linewidth=1.8, label=display_cv(cv))
        for cv in present_cultivars
    ]
    style_legend = ax.legend(handles=style_handles, title="Cultivar (line style)", loc="upper left")
    ax.add_artist(style_legend)

    # x-axis formatting
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m-%Y"))
    plt.xticks(rotation=30)

    ax.set_xlabel("Date")
    if metric == 'fruit':
        ax.set_ylabel("Cumulative fruit count")
        title = "Cumulative fruit count by treatment and cultivar"
    else:
        ax.set_ylabel("Yield [g]")
        title = "Cumulative yield by treatment and cultivar"
    if season == 'summer':
        title += ', Exp. #1'
    elif season == 'winter':
        title += ', Exp. #2'
    ax.set_title(title)

    # === NEW: overlay cumulative assimilated fresh biomass (no cultivars) ===
    if assim_daily is not None and not assim_daily.empty:
        order = ['C', 'T1', 'T2', 'T3']
        base_colors = {'C':'#9ecae1','T1':'#a1d99b','T2':'#fdae6b','T3':'#bcbddc'}
        vivid = {t: _vivid(base_colors[t]) for t in base_colors}

        for t in order:
            sd = assim_daily[assim_daily['treatment'] == t]
            if sd.empty:
                continue
            ax.plot(
                sd['date'], sd['cum_fresh_g'],
                color=vivid[t], linewidth=2.5, alpha=0.9,
                label=f"{t} – assimilated"
            )

        # Add/merge legend entry for assimilation lines
        handles, labels = ax.get_legend_handles_labels()
        # keep unique labels while preserving order
        seen = set()
        uniq = [(h, l) for h, l in zip(handles, labels) if not (l in seen or seen.add(l))]
        ax.legend([h for h, _ in uniq], [l for _, l in uniq], loc="upper left")

    # keep the rest
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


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
            ax.plot(ss["Time"], ss["cum_grams"], label=trt, linewidth=2)
        ax.set_title(f"Cumulative carbon assimilation (grams of fresh biomass) — {m}", pad=12)
        ax.set_xlabel("Time")
        ax.set_ylabel("Cumulative grams per plant")
        ax.legend(title="Treatment")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        plt.show()
    # Build the assimilation daily cumulative table
    assim_daily = prepare_assim_daily(period_all, carbon_frac=0.031)

    # Plot yield with assimilation overlay (summer & winter)
    # df_w = pd.read_csv(paths['yield_winter_dif_nogreen'])
    df_s = pd.read_csv(paths['yield_summer_dif_nogreen'])

    chrono_plot(df_s, "summer", metric='fruit', assim_daily=assim_daily)
    # chrono_plot(df_w, "winter", metric='fruit', assim_daily=assim_daily)

    # ============================
    # NEW LINES — append to bottom
    # ============================

    # ============================
    # NEW LINES — append to bottom
    # ============================

    def prepare_assim_daily_filtered(period_all, yield_dates, model='nrect', carbon_frac=0.031,
                                     plants_per_treatment=15):
        """
        Build per-day cumulative *fresh biomass totals* (grams) per treatment, aligned to yield_dates.
        - Filters to one model (nrect/expo).
        - Starts cumulative at 0 on the first yield date.
        - Multiplies by plants_per_treatment (e.g., 15) to get treatment totals.
        """
        df = period_all.copy()
        df = df[df["model"] == model]

        # daily assimilation per plant (fresh grams) from gain_mol
        df["date"] = pd.to_datetime(df["Time"]).dt.date
        daily = (
            df.groupby(["date", "treatment"], observed=True)["gain_mol"]
            .sum()
            .reset_index()
        )
        # per-plant fresh grams from mol CO2 using carbon fraction
        daily["fresh_g_per_plant"] = daily["gain_mol"] * 12.0 / carbon_frac
        # convert to *treatment totals* by multiplying by number of plants
        daily["fresh_g_total"] = daily["fresh_g_per_plant"] * float(plants_per_treatment)

        # keep only yield dates, fill missing with 0 so we start at 0 on first yield date
        yd = pd.DataFrame({"date": sorted(set(yield_dates))})
        treatments = ["C", "T1", "T2", "T3"]
        grid = yd.assign(key=1).merge(pd.DataFrame({"treatment": treatments, "key": 1}), on="key").drop("key", axis=1)
        daily = grid.merge(daily[["date", "treatment", "fresh_g_total"]],
                           on=["date", "treatment"], how="left").fillna({"fresh_g_total": 0.0})

        daily = daily.sort_values(["treatment", "date"])
        daily["cum_fresh_g_total"] = daily.groupby("treatment", observed=True)["fresh_g_total"].cumsum()
        return daily


    def chrono_plot_with_assim(df, season, metric='yield', assim_daily=None):
        """
        Wrapper around your chrono_plot logic that overlays *solid line* cumulative assimilation
        (treatment totals) on the SAME y-axis as the yield stack.
        """
        # --- Reuse your chrono_plot logic (minimal copy); we stop right before plt.show() ---
        df = df.copy()

        name_map = {'mohammed': 'Mohammed', 'hahms': 'Hahms Gelbe', 'red_robin': 'Red Robin'}

        def display_cv(cv):
            return name_map.get(str(cv).strip().lower(), str(cv))

        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce').dt.date
        df = df.dropna(subset=['timestamp']).sort_values('timestamp')

        required = {'timestamp', 'treatment', 'cultivar'}
        if metric == 'fruit':
            required = required | {'weight'} if 'weight' in df.columns else required  # no-op if fruit counts
        else:
            required = required | {'weight'}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame is missing required columns: {missing}")

        order = ['C', 'T1', 'T2', 'T3']
        df['treatment'] = pd.Categorical(df['treatment'], categories=order, ordered=True)

        if metric == 'fruit':
            grp = df.groupby(['timestamp', 'treatment', 'cultivar'], observed=True).size()
        else:
            grp = df.groupby(['timestamp', 'treatment', 'cultivar'], observed=True)['weight'].sum()

        wide = grp.unstack(['treatment', 'cultivar'], fill_value=0)
        if wide.columns.nlevels != 2:
            raise ValueError("Unexpected columns shape after unstack; need MultiIndex (treatment, cultivar).")

        cum = wide.cumsum()
        base_colors = {'C': '#9ecae1', 'T1': '#a1d99b', 'T2': '#fdae6b', 'T3': '#bcbddc'}

        layers, labels, colors, items = [], [], [], []
        for t in order:
            cvs = [cv for (t2, cv) in cum.columns if t2 == t]
            if not cvs:
                continue
            cultivar_order = ["mohammed", "hahms", "red robin"]
            cvs_sorted = [cv for cv in cultivar_order if cv in cvs] + [cv for cv in sorted(cvs) if
                                                                       cv not in cultivar_order]
            shade_list = _shades(base_colors[t], len(cvs_sorted))
            for cv, col in zip(cvs_sorted, shade_list):
                layers.append(cum[(t, cv)].values)
                labels.append(f"{t} – {cv}")
                colors.append(col)
                items.append((t, cv))

        fig, ax = plt.subplots(figsize=(12, 6))
        if layers:
            ax.stackplot(cum.index, *layers, labels=labels, colors=colors)
        else:
            total = (grp.groupby('timestamp').sum()).cumsum()
            ax.plot(total.index, total.values, linewidth=2)
            plt.show();
            return

        final_by_treat = cum.iloc[-1].groupby(level=0, observed=False).sum()
        bounds, base = [], 0.0
        for t in order:
            h = float(final_by_treat.get(t, 0.0))
            if h > 0:
                bounds.append((t, base, base + h));
                base += h

        for t, y0, y1 in bounds:
            _draw_square_brace(ax, y0, y1, x_axes=0.97, gap_axes=0.01, color="black", lw=1)

        x_brace = 0.97
        text_pad = 0.01
        trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
        for t, y0, y1 in bounds:
            ax.text(x_brace + text_pad, 0.5 * (y0 + y1), t, transform=trans,
                    va='center', ha='left', fontsize=11, color='k')

        label_x = x_brace + 0.02 + 2 * text_pad
        ax.text(label_x, 0.5, "Treatment", transform=ax.transAxes,
                rotation=270, va='center', ha='left', fontsize=12, color='k')

        tops = np.cumsum(np.vstack(layers), axis=0)
        linestyle_map = {'mohammed': 'dotted', 'hahms': 'dashed', 'red robin': 'solid'}
        vivid = {t: _vivid(base_colors[t]) for t in base_colors}
        xdates = cum.index
        for i, (t, cv) in enumerate(items):
            key = str(cv).strip().lower()
            ax.plot(xdates, tops[i], color=vivid[t],
                    linestyle=linestyle_map.get(key, 'solid'), linewidth=1.2)

        present_cultivars = []
        for _, cv in items:
            if cv not in present_cultivars:
                present_cultivars.append(cv)
        style_handles = [
            Line2D([0], [0], color='black',
                   linestyle=linestyle_map.get(str(cv).strip().lower(), 'solid'),
                   linewidth=1.8, label=display_cv(cv))
            for cv in present_cultivars
        ]
        style_legend = ax.legend(handles=style_handles, title="Cultivar (line style)", loc="upper left")
        ax.add_artist(style_legend)

        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m-%Y"))
        plt.xticks(rotation=30)

        ax.set_xlabel("Date")
        if metric == 'fruit':
            ax.set_ylabel("Cumulative fruit count")
            title = "Cumulative fruit count by treatment and cultivar"
        else:
            ax.set_ylabel("Yield [g]")
            title = "Cumulative yield by treatment and cultivar"
        if season == 'summer':
            title += ', Exp. #1'
        elif season == 'winter':
            title += ', Exp. #2'
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        # === NEW: overlay solid-line cumulative assimilation totals on SAME y-axis ===
        if assim_daily is not None and not assim_daily.empty:
            # Align to the same dates used in the yield stack (cum.index)
            date_index = list(cum.index)
            order = ['C', 'T1', 'T2', 'T3']  # plot in this order; C first (bottom conceptually)

            for t in order:
                sd = assim_daily[assim_daily['treatment'] == t]
                s_map = dict(zip(sd['date'], sd['cum_fresh_g_total']))
                y = [float(s_map.get(d, 0.0)) for d in date_index]
                # solid lines, vivid colors, slightly thicker
                ax.plot(date_index, y, color=vivid[t], linewidth=2.5, alpha=0.95, label=f"{t} – assimilated (total)")

            # Merge legends (avoid duplicates)
            handles1, labels1 = ax.get_legend_handles_labels()
            seen = set()
            uniq = [(h, l) for h, l in zip(handles1, labels1) if not (l in seen or seen.add(l))]
            ax.legend([h for h, _ in uniq], [l for _, l in uniq], loc="upper left")

        plt.tight_layout()
        plt.show()


    # ---------- Build filtered assimilation aligned to yield dates (TOTALS = x15) ----------
    df_s = pd.read_csv(paths['yield_summer_dif_nogreen'])
    df_s['timestamp'] = pd.to_datetime(df_s['timestamp'], errors='coerce').dt.date
    yield_dates = df_s['timestamp'].dropna().sort_values().unique()

    # Choose model for assimilation overlay ('nrect' or 'expo')
    assim_daily = prepare_assim_daily_filtered(period_all, yield_dates, model='nrect', carbon_frac=0.031,
                                               plants_per_treatment=15)

    # ---------- Plot with assimilation overlay; use metric='yield' as requested ----------
    chrono_plot_with_assim(df_s, "summer", metric='yield', assim_daily=assim_daily)