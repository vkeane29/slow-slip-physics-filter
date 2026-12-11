"""Data for Figs. S2-S12: every fitted series of each margin, with the mean two-mode fit, the range of the 15 runs
and the transitions; Cascadia with its single-mode fit.

    python -m figures.figS_fits_data   -> figures/output/figS_fits_<region>.npz
"""
import glob
import os

import numpy as np
import pandas as pd

from figures.fig4_data import ensemble
from paper_tests.tools import MARGINS
from physics_filter.series import RESULTS, excluded


def cascadia():
    """Cascadia is shown with the single-mode fit of the main text (one step at the 2015.7 antenna change)."""
    single = pd.read_csv(f'{RESULTS}/paper/cascadia_single_mode_series.csv')
    out = {}
    for i, (key, g) in enumerate(single.groupby('station', sort=True)):
        t, u, model = g.t.values, g.u.values, g.model.values
        r2 = 1 - np.sum((u - model) ** 2) / np.sum((u - u.mean()) ** 2)
        out.update({f'{i}_key': key, f'{i}_t': t, f'{i}_u': u, f'{i}_model': model, f'{i}_lo': np.full(len(t), np.nan),
                    f'{i}_hi': np.full(len(t), np.nan), f'{i}_onsets': np.array([]), f'{i}_r2': r2})
    np.savez('figures/output/figS_fits_cascadia.npz', n=single.station.nunique(), name='Cascadia', **out)


cascadia()
for region, (name, _) in MARGINS.items():
    if region == 'cascadia':
        continue
    out = {}
    paths = [p for p in sorted(glob.glob(f'{RESULTS}/fits/{region}/*.npz')) if not excluded(region, os.path.basename(p)[:-4])]
    for i, path in enumerate(paths):
        fit = np.load(path)
        t, u, model = fit['t'], fit['u'], fit['model']
        runs = ensemble(t, u, fit['params'], fit['boundaries'])
        out.update({f'{i}_key': os.path.basename(path)[:-4], f'{i}_t': t, f'{i}_u': u, f'{i}_model': model,
                    f'{i}_lo': np.nanmin(runs, 0), f'{i}_hi': np.nanmax(runs, 0), f'{i}_onsets': np.sort(fit['onsets']),
                    f'{i}_r2': float(fit['r2'])})
    np.savez(f'figures/output/figS_fits_{region}.npz', n=len(paths), name=name, **out)
    print(name, len(paths))
