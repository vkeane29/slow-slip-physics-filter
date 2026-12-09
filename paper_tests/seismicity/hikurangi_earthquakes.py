"""Hikurangi transitions and nearby earthquakes (Table S6), and the earthquakes that left a jump at GISB.

The null shifts the transitions of all seven stations together by one random circular lag.

    python -m paper_tests.seismicity.hikurangi_earthquakes   -> results/paper/hikurangi_alignment.csv, gisb_jumps.csv
"""
import numpy as np
import pandas as pd

from physics_filter.series import CONFIG, DAYS
from paper_tests.tools import OUT, catalog, distance_km, fits

CLASSES = [('USGS M5+, <60 km deep, 300 km', 'nz_usgs_m5', 5.0, 60, 300),
           ('USGS M5.5+, <60 km deep, 300 km', 'nz_usgs_m5', 5.5, 60, 300),
           ('GeoNet M4.5+, <40 km deep, 150 km', 'nz', 4.5, 40, 150),
           ('GeoNet M4+, <40 km deep, 100 km', 'nz', 4.0, 40, 100)]

fit_list = fits('nz')
start = min(f['t'][0] for f in fit_list)
span = max(f['t'][-1] for f in fit_list) - start
rng = np.random.default_rng(1)
lags = rng.uniform(0, span, 5000)


def shift(onsets, t, lag):
    a, b = t[0], t[-1]
    return a + (onsets - a + lag) % (b - a)


rows = []
for name, source, m_min, max_depth, max_km in CLASSES:
    quakes = catalog(source)
    quakes = quakes[(quakes.mag >= m_min) & (quakes.depth < max_depth)]
    near = [quakes[distance_km(quakes.latitude.values, quakes.longitude.values, *f['coords']) <= max_km].t_dec.values
            for f in fit_list]
    for window in (30, 60, 90):
        def with_quake(lag):
            n = 0
            for f, times in zip(fit_list, near):
                onsets = shift(f['onsets'], f['t'], lag) if lag else f['onsets']
                n += int((np.abs(times[None, :] - onsets[:, None]) <= window / DAYS).any(1).sum())
            return n

        observed = with_quake(0)
        null = np.array([with_quake(lag) for lag in lags])
        rows.append(dict(earthquakes=name, window_d=window, transitions=sum(len(f['onsets']) for f in fit_list),
                         with_one=observed, expected=round(null.mean(), 1), p=round(float(np.mean(null >= observed)), 4)))
result = pd.DataFrame(rows)
result.to_csv(f'{OUT}/hikurangi_alignment.csv', index=False)
print(result.to_string(index=False))

gisb = next(f for f in fit_list if f['st'] == 'GISB')
events = pd.read_csv(f'{CONFIG}/gisb_earthquakes.csv')
rows = []
for window in (60, 90, 120):
    for label, times in [('jump at GISB', events[events.jump == 1].t.values), ('no jump', events[events.jump == 0].t.values)]:
        def near_transition(onsets):
            return int((np.abs(times[:, None] - onsets[None, :]) <= window / DAYS).any(1).sum())

        observed = near_transition(gisb['onsets'])
        null = np.array([near_transition(shift(gisb['onsets'], gisb['t'], lag))
                         for lag in rng.uniform(0, gisb['t'][-1] - gisb['t'][0], 5000)])
        rows.append(dict(events=label, window_d=window, n=len(times), near_transition=observed,
                         expected=round(null.mean(), 1), p=round(float(np.mean(null >= observed)), 4)))
result = pd.DataFrame(rows)
result.to_csv(f'{OUT}/gisb_jumps.csv', index=False)
print(result.to_string(index=False))
