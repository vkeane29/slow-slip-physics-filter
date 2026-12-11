"""Data for Fig. 3: GISB displacement, the 15 runs and mean of the two-mode fit, phi, transitions, the M5+ earthquakes
that left a jump at GISB, and the phase spaces of the raw data, the Savitzky-Golay filter and the physics filter.

As in Fig. 2, the physics filter is smoothed with a 31-day Savitzky-Golay filter before embedding.
A phase space point is labelled red mode when the physics filter spans at least 17.5 mm within its delay window (the
midpoint of the red and black mode amplitudes, 25 and 10 mm) and black mode otherwise; each day of the displacement
takes the label of the delay window centred on it.

    python -m figures.fig3_data   -> figures/output/fig3_data.npz, fig3_earthquakes.csv
"""
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from physics_filter.model import simulate
from physics_filter.phase_space import daily, embed, first_ami_minimum, principal_components
from physics_filter.series import CONFIG, DATA, RESULTS, modes

STATION = 'GISB'
SPLIT_MM = 17.5

fit = np.load(f'{RESULTS}/fits/nz/{STATION}.npz')
t, u, model, phi_runs, params, bounds = fit['t'], fit['u'], fit['model'], fit['phi'], fit['params'], fit['boundaries']

red, black = modes()
runs = []
for run_params in params:
    level, curve = u[0], np.full(len(t), np.nan)
    for (a, b), p in zip(zip(bounds[:-1], bounds[1:]), run_params):
        m = (t >= a) & (t < b) if b < t[-1] else (t >= a) & (t <= b)
        if m.sum() < 2 or np.isnan(p).any():
            continue
        curve[m] = simulate(t[m], red, black, p)[0] + level
        level = curve[m][-1]
    runs.append(curve)
runs = np.array(runs)

day, raw = daily(t, u)
_, physics = daily(t, model)
_, phi = daily(t, np.nanmean(phi_runs, 0))
filtered = {'raw': raw, 'savgol': savgol_filter(raw, 31, 3), 'physics': savgol_filter(physics, 31, 2)}
out = dict(t=t, u=u, model=model, runs=runs, phi_runs=phi_runs, phi_mean=np.nanmean(phi_runs, 0),
           onsets=fit['onsets'], day=day, phi_day=phi, **{f'series_{k}': v for k, v in filtered.items()})
for name, y in filtered.items():
    lag = first_ami_minimum(y)
    vectors = embed(y, lag)
    out[f'pcs_{name}'] = principal_components(vectors)
    out[f'lag_{name}'] = lag
    if name == 'physics':
        n = len(vectors)
        window = np.array([np.ptp(y[i:i + 2 * lag + 1]) for i in range(n)])
        out['window_range'] = window
        out['red_mode'] = window >= SPLIT_MM
        red_day = np.zeros(len(day), bool)
        red_day[lag:lag + n] = out['red_mode']
        out['red_t'] = np.interp(t, day, red_day.astype(float)) > 0.5
np.savez('figures/output/fig3_data.npz', **out)

quakes = pd.read_csv(f'{CONFIG}/gisb_earthquakes.csv').query('jump == 1').copy()
catalog = pd.read_csv(f'{DATA}/catalogs/nz_usgs_m5.csv')
depths = []
for _, q in quakes.iterrows():
    match = catalog[(np.abs(catalog.t_dec - q.t) < 0.03) & (np.abs(catalog.mag - q.mag) <= 0.1)]
    depths.append(round(float(match.depth.iloc[0])) if len(match) else np.nan)
quakes['depth_km'] = depths
quakes['date'] = pd.to_datetime((quakes.t - 1970) * 365.25, unit='D', origin='unix').dt.strftime('%b %Y')
quakes[['t', 'date', 'mag', 'depth_km']].to_csv('figures/output/fig3_earthquakes.csv', index=False)
print({k: int(out[f'lag_{k}']) for k in filtered})
print(quakes[['date', 'mag', 'depth_km']].to_string(index=False))
