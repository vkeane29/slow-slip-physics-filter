"""Modal weight phi at the time of each near-station earthquake against random times (Text S7).

phi is ranked within each series (0 = lowest, just after a reset). The mean rank at the earthquakes is
compared with the same earthquakes after shifting every series of a margin by one random circular lag.

    python -m paper_tests.seismicity.phi   -> results/paper/phi_at_earthquakes.csv
"""
import numpy as np
import pandas as pd

from physics_filter.series import DAYS
from paper_tests.tools import MARGINS, OUT, catalog, fits, select

N_LAGS = 1000
rng = np.random.default_rng(99)

rows = []
for region, (name, _) in MARGINS.items():
    fit_list = fits(region)
    quakes, m_min = select(catalog(region), fit_list)
    grids = []
    for f in fit_list:
        day = np.arange(f['t'][0], f['t'][-1], 1 / DAYS)
        phi = np.interp(day, f['t'], np.nan_to_num(f['phi']))
        rank = (np.argsort(np.argsort(phi)) + 0.5) / len(phi)
        times = quakes[(quakes.st == f['st']) & (quakes.t_dec >= day[0]) & (quakes.t_dec <= day[-1])].t_dec.values
        grids.append((rank, np.searchsorted(day, times).clip(0, len(day) - 1)))
    if not sum(len(i) for _, i in grids):
        continue

    def mean_rank(lag):
        values = [rank[(idx - int(lag * len(rank))) % len(rank)] for rank, idx in grids if len(idx)]
        return np.mean(np.concatenate(values))

    observed = mean_rank(0.0)
    null = np.array([mean_rank(rng.uniform()) for _ in range(N_LAGS)])
    rows.append(dict(margin=name, Mmin=round(m_min, 1), quakes=int(sum(len(i) for _, i in grids)),
                     phi_rank=round(observed, 3), random=round(null.mean(), 3),
                     p_low=round(float(np.mean(null <= observed)), 3), p_high=round(float(np.mean(null >= observed)), 3)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f'{OUT}/phi_at_earthquakes.csv', index=False)
