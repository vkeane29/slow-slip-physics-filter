"""Cascadia tremor (PNSN) within 100 km of each station, inside and outside its release windows (Fig. S13).

    python -m paper_tests.seismicity.tremor   -> results/paper/cascadia_tremor.csv, cascadia_tremor_daily.csv
"""
import numpy as np
import pandas as pd

from physics_filter.series import DAYS
from paper_tests.tools import OUT, catalog, distance_km, fits, rate

tremor = catalog('cascadia_tremor')
rows, daily = [], []
for f in fits('cascadia'):
    start = max(f['t'][0], tremor.t_dec.min())
    day = np.arange(start, f['t'][-1], 1 / DAYS)
    mask = np.zeros(len(day), bool)
    for a, b in f['releases']:
        mask |= (day >= a) & (day <= max(b, a + 10 / DAYS))
    near = tremor[distance_km(tremor.latitude.values, tremor.longitude.values, *f['coords']) <= 100].assign(st=f['st'])
    n_releases = int(sum(start < a for a, _ in f['releases']))
    rows.append(dict(station=f['st'], releases=n_releases, **rate([(f['st'], day, mask)], near, 2000)))
    counts = np.histogram(near.t_dec, np.append(day, day[-1] + 1 / DAYS))[0]
    daily.append(pd.DataFrame(dict(station=f['st'], t=day, tremor=counts, release=mask)))

result = pd.DataFrame(rows)
result.to_csv(f'{OUT}/cascadia_tremor.csv', index=False)
pd.concat(daily).to_csv(f'{OUT}/cascadia_tremor_daily.csv', index=False)
print(result.to_string(index=False))
