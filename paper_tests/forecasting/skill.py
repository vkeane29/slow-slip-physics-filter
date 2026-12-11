"""Forecast skill against random futures, direction and release size (Table S11, Section 5).

Skill is the rank of the RMSE between a forecast and the displacement after its start among the RMSEs
against the displacement after 300 random dates at the same station (50 = no information).

    python -m paper_tests.forecasting.skill   -> results/paper/forecast_skill.csv, forecast_summary.csv, forecast_table.csv,
                                                forecast_transitions.csv
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from physics_filter.series import DAYS, RESULTS, excluded
from paper_tests.tools import MARGINS, OUT

LABELS = ['physics model', 'Savitzky-Golay', 'raw']
HORIZONS = (90, 180, 365)
rng = np.random.default_rng(11)


def region_of(name):
    matches = [r for r in MARGINS if name.startswith(r + '_')]
    return max(matches, key=len) if matches else None


def score(paths):
    rows, drops = [], []
    for path in paths:
        name = os.path.basename(path)[:-4]
        region = region_of(name)
        if not region:
            continue
        key = name[len(region) + 1:].rsplit('_T', 1)[0]
        if excluded(region, key):
            continue
        z = np.load(path)
        day, U, T = z['g'], z['U'], float(z['T'])
        ok = ~np.isnan(U)
        smoothed = median_filter(np.interp(day, day[ok], U[ok]), 15)

        def change(start, h):
            return np.interp(start + h, day, smoothed) - np.interp(start, day, smoothed)

        windows = np.load(f'{RESULTS}/fits/{region}/{key}.npz')['releases']
        a, b = windows[np.argmin(np.abs(windows[:, 0] - T))]
        U31 = median_filter(np.nan_to_num(U, nan=np.nanmedian(U)), 31)
        release = (day >= a - 10 / DAYS) & (day <= max(b, a + 30 / DAYS))
        observed_release = U31[release][0] - U31[release].min() if release.sum() > 2 else np.nan

        for n, start in enumerate(z['starts']):
            for j, label in enumerate(LABELS):
                path_j = z[f'P{j}'][n][:, 0]
                largest_drop = max([path_j[i] - path_j[i:i + 60].min() for i in range(5, len(path_j) - 1)] + [0.0])
                drops.append(dict(region=region, key=key, T=T, series=label, release_size=largest_drop / observed_release))
            for H in HORIZONS:
                h = np.arange(1, H + 1) / DAYS
                if start + h[-1] > day[-1]:
                    continue
                candidates = day[(day > day[0] + 0.3) & (day < day[-1] - h[-1]) & (np.abs(day - start) > 0.5)]
                if len(candidates) < 50:
                    continue
                observed = change(start, h)
                random_starts = rng.choice(candidates, 300)
                before = (day >= start - 90 / DAYS) & (day <= start)
                slope = np.polyfit(day[before], smoothed[before], 1)[0] if before.sum() > 20 else 0.0
                row = dict(region=region, key=key, T=T, days_before=int(round((T - start) * DAYS)), H=H)
                for j, label in enumerate(LABELS + ['trend']):
                    if label == 'trend':
                        forecast = slope * h
                    else:
                        tp, P = z[f'tp{j}'][n], z[f'P{j}'][n][:, 0]
                        forecast = np.interp(start + h, tp, P) - np.interp(start, tp, P, left=P[0])
                    error = np.sqrt(np.mean((forecast - observed) ** 2))
                    random_errors = [np.sqrt(np.mean((forecast - change(s, h)) ** 2)) for s in random_starts]
                    row[f'{label}|pct'] = np.mean([e < error for e in random_errors])
                    row[f'{label}|sign'] = float(np.sign(forecast[-1]) == np.sign(observed[-1]))
                rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(drops)


def bootstrap(d, column):
    per_series = d.groupby(['region', 'key'])[column].mean().dropna().values
    means = [rng.choice(per_series, len(per_series)).mean() for _ in range(3000)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return per_series.mean(), lo, hi


skill, drops = score(sorted(glob.glob(f'{RESULTS}/forecasts/traj/*.npz')))
skill.to_csv(f'{OUT}/forecast_skill.csv', index=False)

summary = []
for H in HORIZONS:
    for group, d in [('Hikurangi', skill[skill.region == 'nz']), ('other margins', skill[skill.region != 'nz'])]:
        for column in [c for c in skill if '|' in c]:
            mean, lo, hi = bootstrap(d[d.H == H], column)
            summary.append(dict(H=H, group=group, test=column, mean=round(mean, 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3)))
summary = pd.DataFrame(summary)
summary.to_csv(f'{OUT}/forecast_summary.csv', index=False)

release_size = drops.groupby(['region', 'key', 'T', 'series']).release_size.median().groupby(['region', 'series']).median().unstack()
one_year = skill[skill.H == 365]
table = []
for region, (name, _) in MARGINS.items():
    pct = one_year[one_year.region == region].groupby('key')[[f'{l}|pct' for l in LABELS + ['trend']]].mean().mean()
    table.append(dict(margin=name, transitions=drops[drops.region == region].groupby(['key', 'T']).ngroups,
                      **{f'pct {l}': round(100 * pct[f'{l}|pct']) for l in LABELS + ['trend']},
                      **{f'release {l}': round(release_size.loc[region, l], 2) for l in LABELS}))
table = pd.DataFrame(table)
table.to_csv(f'{OUT}/forecast_table.csv', index=False)

per_transition = one_year.groupby(['region', 'key', 'T'])['physics model|pct'].mean().reset_index()
others = per_transition[per_transition.region != 'nz']
print(f"outside Hikurangi, {int((others['physics model|pct'] < 0.2).sum())} of {len(others)} transitions beat 80% of random futures "
      f"({0.2 * len(others):.1f} expected without information)")
per_transition.to_csv(f'{OUT}/forecast_transitions.csv', index=False)
print(table.to_string(index=False))
print(summary[(summary.H == 365) & summary.test.str.endswith('pct')].to_string(index=False))
