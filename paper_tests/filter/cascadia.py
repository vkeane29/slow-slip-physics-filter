"""Cascadia single-mode fit (Section 3.1, Text S3): one periodic cycle with a free period, a trend, and a
step in phase and level at the 2015.7 antenna change.

The cycle shapes are the ALBH mode of Poulet et al. (2014) and the red and black modes. ALBH is also
fitted without the step and with a free step time.

    python -m paper_tests.filter.cascadia   -> results/paper/cascadia_single_mode.csv, cascadia_single_mode_series.csv
"""
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from scipy.signal import find_peaks

from physics_filter.model import load_mode
from physics_filter.series import DAYS, MODES
from paper_tests.tools import OUT, fits

SHAPES = {'ALBH': 'epsdot_ALBH.mat', 'red': 'epsdot_Gr1.1e-06_GISB_big.mat', 'black': 'epsdot_Gr2.5e-06_GISB_small.mat'}
ANTENNA_CHANGE = 2015.70


def one_cycle(filename):
    """One detrended cycle of a mode, starting at its second release, and the period."""
    mode = load_mode(f'{MODES}/{filename}')
    x = np.arange(3, 13.9, 1 / DAYS)
    y = mode(x)
    y = y - np.polyval(np.polyfit(x, y, 1), x)
    rate = -np.gradient(y)
    peaks, _ = find_peaks(rate, height=0.5 * rate.max(), distance=100)
    period = float(np.median(np.diff(x[peaks])))
    cycle = y[(x >= x[peaks[1]]) & (x < x[peaks[1]] + period)]
    return cycle - cycle.mean(), period


def fit(t, u, cycle, period, step):
    """Fit amplitude, time scale, phase, trend, offset and the step (fixed time, none, or 'free')."""
    n = len(cycle)
    t0 = t[0]

    def shape(tt):
        return cycle[np.floor((tt % period) / period * n).astype(int) % n]

    bins = np.digitize(t, np.arange(t[0], t[-1], 5 / DAYS))
    t5 = np.array([t[bins == j].mean() for j in np.unique(bins)])
    u5 = np.array([u[bins == j].mean() for j in np.unique(bins)])

    def model(p, tt):
        step_time = p[7] if step == 'free' else step
        after = (tt >= step_time) if step_time is not None else np.zeros(len(tt), bool)
        return p[0] * shape(p[1] * (tt - t0) + p[2] + after * p[5]) + p[3] * (tt - t0) + p[4] + after * p[6]

    bounds = [(0, 90 / np.ptp(cycle)), (period / 1.7, period / 0.75), (0, period), (-5, 5), (-20, 20), (0, period), (-10, 10)]
    if step == 'free':
        bounds.append((t[0] + 2, t[-1] - 2))
    res = differential_evolution(lambda p: np.mean((model(p, t5) - u5) ** 2), bounds, seed=1, tol=1e-7, maxiter=3000, popsize=30)
    m = model(res.x, t)
    r2 = 1 - np.sum((u - m) ** 2) / np.sum((u - u.mean()) ** 2)
    return r2, period / res.x[1], (res.x[7] if step == 'free' else step), m


rows, series_out = [], {}
for name, filename in SHAPES.items():
    cycle, period = one_cycle(filename)
    for step in ([ANTENNA_CHANGE, None, 'free'] if name == 'ALBH' else [ANTENNA_CHANGE]):
        for f in fits('cascadia'):
            r2, fitted_period, step_time, model = fit(f['t'], f['u'], cycle, period, step)
            label = '2015.70' if step == ANTENNA_CHANGE else ('none' if step is None else 'free')
            rows.append(dict(shape=name, step=label, station=f['st'], r2=round(r2, 3), period=round(fitted_period, 2),
                             step_time=None if step_time is None else round(step_time, 2)))
            if name == 'ALBH' and step == ANTENNA_CHANGE:
                series_out[f['st']] = (f['t'], f['u'], model)
            print(rows[-1], flush=True)
result = pd.DataFrame(rows)
result.to_csv(f'{OUT}/cascadia_single_mode.csv', index=False)
pd.concat([pd.DataFrame(dict(station=s, t=t, u=u, model=m)) for s, (t, u, m) in series_out.items()]).to_csv(
    f'{OUT}/cascadia_single_mode_series.csv', index=False)
print(result.groupby(['shape', 'step']).r2.median())
