"""Data for Fig. 2: ALBH displacement, Savitzky-Golay filter and single-mode physics filter, and their phase spaces.
Before embedding, the physics filter is smoothed with a 31-day Savitzky-Golay filter (second order), which removes
day-scale kinks of the interpolated solver output. Delay vectors within 15 days of the 2015.7 antenna step are left
out of the drawing.

    python -m figures.fig2_data   -> figures/output/fig2_data.npz
"""
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from physics_filter.phase_space import daily, embed, first_ami_minimum, principal_components
from physics_filter.series import RESULTS

STATION = 'ALBH'
ANTENNA_CHANGE = 2015.70

fit = pd.read_csv(f'{RESULTS}/paper/cascadia_single_mode_series.csv').query('station == @STATION')
t, u, model = fit.t.values, fit.u.values, fit.model.values
day, raw = daily(t, u)
_, physics = daily(t, model)
filtered = {'raw': raw, 'savgol': savgol_filter(raw, 31, 3), 'physics': savgol_filter(physics, 31, 2)}

out = dict(t=t, u=u, model=model, day=day, series_physics_fit=physics, **{f'series_{k}': v for k, v in filtered.items()})
for name, y in filtered.items():
    lag = first_ami_minimum(y)
    pcs = principal_components(embed(y, lag))
    if name == 'physics':
        near_step = embed((np.abs(day - ANTENNA_CHANGE) <= 15 / 365.25).astype(float), lag).max(1) > 0
        after = embed((day >= ANTENNA_CHANGE).astype(float), lag)
        pcs[near_step | (after.min(1) != after.max(1))] = np.nan
    out[f'pcs_{name}'] = pcs
    out[f'lag_{name}'] = lag
np.savez('figures/output/fig2_data.npz', **out)
print({k: int(out[f'lag_{k}']) for k in filtered}, 'saved figures/output/fig2_data.npz')
