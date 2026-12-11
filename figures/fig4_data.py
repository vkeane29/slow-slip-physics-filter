"""Data for Fig. 4: the best-fitting series (highest R2) of each of the nine other margins, with its fit, transitions
and the phase space of the physics filter (31-day Savitzky-Golay smoothing before embedding, as in Figs. 2 and 3).
Each phase space point is labelled with the segment that contains the middle of its delay window, and points whose
delay window touches a data gap longer than 30 days are left out.

    python -m figures.fig4_data   -> figures/output/fig4_data.npz
"""
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from physics_filter.model import simulate
from physics_filter.phase_space import daily, embed, first_ami_minimum, principal_components
from physics_filter.series import RESULTS, modes
from paper_tests.tools import MARGINS

GAP = 30 / 365.25
START = {'ecuador': 2020.2}
ORDER = ['nz_south', 'boso', 'bungo', 'yaeyama', 'cook_inlet', 'nicoya', 'guerrero', 'oaxaca', 'ecuador']

red, black = modes()


def ensemble(t, u, params, bounds):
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
    return np.array(runs)


def main():
    table = pd.read_csv(f'{RESULTS}/paper/fit_table.csv')
    out = {}
    for i, region in enumerate(ORDER):
        name = MARGINS[region][0]
        rows = table[table.margin == name]
        key = rows.loc[rows.r2.idxmax(), 'series']
        fit = np.load(f'{RESULTS}/fits/{region}/{key}.npz')
        t, u, model, onsets = fit['t'], fit['u'], fit['model'], np.sort(fit['onsets'])
        runs = ensemble(t, u, fit['params'], fit['boundaries'])
        print('  mean matches model:', np.allclose(np.nanmean(runs, 0), model, equal_nan=True))
        keep = t >= START.get(region, -np.inf)
        t, u, model, runs, onsets = t[keep], u[keep], model[keep], runs[:, keep], onsets[onsets >= t[keep][0]]
        day, physics = daily(t, model)
        smooth = savgol_filter(physics, 31, 2)
        lag = first_ami_minimum(smooth)
        pcs = principal_components(embed(smooth, lag))
        gaps = np.where(np.diff(t) > GAP)[0]
        in_gap = np.zeros(len(day), bool)
        for g in gaps:
            in_gap |= (day > t[g]) & (day < t[g + 1])
        pcs[embed(in_gap.astype(float), lag).max(1) > 0] = np.nan
        centre = day[lag:lag + len(pcs)]
        out.update({f'{i}_name': name, f'{i}_key': key, f'{i}_r2': float(fit['r2']), f'{i}_t': t, f'{i}_u': u,
                    f'{i}_model': model, f'{i}_lo': np.nanmin(runs, 0), f'{i}_hi': np.nanmax(runs, 0), f'{i}_onsets': onsets, f'{i}_segment_t': np.searchsorted(onsets, t),
                    f'{i}_pcs': pcs, f'{i}_segment_pc': np.searchsorted(onsets, centre), f'{i}_lag': lag})
        print(name, key, round(float(fit['r2']), 2), 'lag', lag, 'segments', len(onsets) + 1)
    np.savez('figures/output/fig4_data.npz', n=len(ORDER), **out)


if __name__ == '__main__':
    main()
