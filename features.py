import numpy as np
import pandas as pd 
def compute_capacity(cycle_df):
    cycle_df = cycle_df.sort_values('Time').reset_index(drop=True)
    t = cycle_df['Time'].values
    i = cycle_df['Current_measured'].values
    dt = np.diff(t, prepend=t[0])
    return np.sum(np.abs(i) * dt) / 3600

def compute_resistance_proxy(cycle_df, n_settle=5):
    cycle_df = cycle_df.sort_values('Time').reset_index(drop=True)
    v0, i0 = cycle_df['Voltage_measured'].iloc[0], cycle_df['Current_measured'].iloc[0]
    v1, i1 = cycle_df['Voltage_measured'].iloc[n_settle], cycle_df['Current_measured'].iloc[n_settle]
    d_v, d_i = v0 - v1, i1 - i0
    return abs(d_v / d_i) if abs(d_i) > 1e-6 else np.nan

def build_battery_trend(battery_id, metadata, data_dir):
    disc = metadata[(metadata.battery_id==battery_id) & (metadata.type=='discharge')].sort_values('uid').reset_index(drop=True)
    rows = []
    for cycle_num, row in enumerate(disc.itertuples(), start=1):
        cycle_df = pd.read_csv(f"{data_dir}/data/{row.filename}")
        rows.append({
            'cycle_number': cycle_num,
            'capacity': compute_capacity(cycle_df),
            'R_apparent': compute_resistance_proxy(cycle_df),
        })
    return pd.DataFrame(rows)

def find_eol_cycle(trend, threshold_frac=0.75):
    initial_cap = trend['capacity'].iloc[0]
    below = trend[trend['capacity'] <= threshold_frac * initial_cap]
    return below['cycle_number'].iloc[0] if len(below) else None

def extract_features(trend_upto, window=5):
    recent = trend_upto.tail(window)
    return {
        'current_capacity': recent['capacity'].iloc[-1],
        'capacity_slope': np.polyfit(recent['cycle_number'], recent['capacity'], 1)[0],
        'current_R': recent['R_apparent'].iloc[-1],
        'R_slope': np.polyfit(recent['cycle_number'], recent['R_apparent'], 1)[0],
    }

def classify_cycle(cycle_df, min_rows=20, min_duration_sec=60):
    """Heuristically identify whether a raw cycle file is a real discharge cycle."""
    required_cols = {'Time', 'Current_measured', 'Voltage_measured'}
    if not required_cols.issubset(cycle_df.columns):
        return 'skipped_impedance_or_unknown'

    if len(cycle_df) < min_rows:
        return 'skipped_too_short'
    duration = cycle_df['Time'].max() - cycle_df['Time'].min()
    if duration < min_duration_sec:
        return 'skipped_too_short'
    median_current = cycle_df['Current_measured'].median()
    if median_current < -0.05:
        return 'discharge'
    elif median_current > 0.05:
        return 'skipped_charge_cycle'
    else:
        return 'skipped_unclear'