"""Quality norms of the one-year forecasts (Text S8, Table S13), physics filter against Savitzky-Golay filter.

Amplitude: range of the forecast over the observed range.
Recurrence: twice the lag of the first autocorrelation minimum of the detrended forecast, over the median interval
    between earlier transitions (series with a recurrence below 700 days).
Release occurrence: the largest 60-day drop of the forecast reaches half the observed release.
Release timing: the same, with the drop within 90 days of the transition.
RMSE: one-year RMSE over the observed range, with its split into offset, amplitude and timing terms.

Per series, the ratio norms (amplitude, recurrence, RMSE) are the median over its forecasts and the release norms the
share of its forecasts; series are compared with a paired Wilcoxon test. Amplitude and recurrence are reported as the
median ratio and as the typical factor away from 1, exp(median |log ratio|). Cascadia, fitted with
a single mode in the main text, is left out.

    python -m paper_tests.forecasting.norms   -> results/paper/forecast_norms_rows.csv, forecast_norms.csv
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.stats import spearmanr, wilcoxon

from physics_filter.series import DAYS, RESULTS, excluded
from paper_tests.tools import MARGINS, OUT

INPUTS = {0: 'physics', 1: 'savgol', 2: 'raw'}
H = np.arange(1, 366) / DAYS


def region_of(name):
    found = [r for r in MARGINS if name.startswith(r + '_')]
    return max(found, key=len) if found else None


def cycle_length(f):
    g = f - np.polyval(np.polyfit(H, f, 1), H)
    ac = np.correlate(g - g.mean(), g - g.mean(), 'full')[len(g) - 1:]
    ac = ac / ac[0] if ac[0] else ac
    minima = np.where((ac[1:-1] < ac[:-2]) & (ac[1:-1] < ac[2:]) & (ac[1:-1] < -0.1))[0]
    return 2 * (minima[0] + 1) if len(minima) else np.nan


def signal_to_noise(t, u):
    day = np.arange(t[0], t[-1], 1 / DAYS)
    y = np.interp(day, t, u)
    scatter = np.std(y - median_filter(y, 31))
    return (np.percentile(y, 95) - np.percentile(y, 5)) / scatter


rows = []
for path in sorted(glob.glob(f'{RESULTS}/forecasts/traj/*.npz')):
    name = os.path.basename(path)[:-4]
    region = region_of(name)
    if region in (None, 'cascadia'):
        continue
    key = name[len(region) + 1:].rsplit('_T', 1)[0]
    if excluded(region, key):
        continue
    z = np.load(path)
    day, U, T = z['g'], z['U'], float(z['T'])
    ok = ~np.isnan(U)
    filled = np.interp(day, day[ok], U[ok])
    smooth15, smooth31 = median_filter(filled, 15), median_filter(filled, 31)
    mean61 = uniform_filter1d(filled, 61, mode='nearest')
    fit = np.load(f'{RESULTS}/fits/{region}/{key}.npz')
    onsets = np.sort(fit['onsets'])
    past = onsets[onsets < z['starts'][0]]
    recurrence = np.median(np.diff(past)) * DAYS if len(past) >= 3 else np.nan
    w = fit['releases']
    a, b = w[np.argmin(np.abs(w[:, 0] - T))]
    during = (day >= a - 10 / DAYS) & (day <= max(b, a + 30 / DAYS))
    size = smooth31[during][0] - smooth31[during].min() if during.sum() > 2 else np.nan
    if not size > 0:
        continue
    base = dict(region=region, margin=MARGINS[region][0], key=key, T=T, r2=float(fit['r2']), cycles=len(onsets),
                snr=signal_to_noise(fit['t'], fit['u']), recurrence=recurrence)
    for n, start in enumerate(z['starts']):
        full = start + H[-1] <= day[-1]
        obs = np.interp(start + H, day, smooth15) - np.interp(start, day, smooth15)
        path61 = np.interp(start + H, day, mean61) - np.interp(start, day, mean61)
        row = dict(base, n=n, days_before=round((T - start) * DAYS))
        for j, label in INPUTS.items():
            f = np.interp(start + H, z[f'tp{j}'][n], z[f'P{j}'][n][:, 0])
            f = f - f[0]
            drops = np.array([f[i] - f[i:i + 60].min() for i in range(len(f) - 1)])
            i = int(np.argmax(drops))
            caught = drops[i] >= 0.5 * size
            row[f'{label}|caught'] = float(caught)
            row[f'{label}|timing'] = float(caught and abs(start + H[i] - T) * DAYS <= 90)
            row[f'{label}|cycle'] = cycle_length(f)
            if full:
                so, sf = obs.std(), f.std()
                r = np.corrcoef(f, obs)[0, 1] if sf > 0 else 0.0
                scale = np.ptp(obs)
                row[f'{label}|amplitude'] = np.ptp(f) / scale
                row[f'{label}|rmse'] = np.sqrt(np.mean((f - obs) ** 2)) / scale
                row[f'{label}|r'] = r
                row[f'{label}|offset'] = (f.mean() - obs.mean()) ** 2 / scale ** 2
                row[f'{label}|amp_term'] = (sf - so) ** 2 / scale ** 2
                row[f'{label}|timing_term'] = 2 * sf * so * (1 - r) / scale ** 2
                row[f'{label}|path_corr'] = np.corrcoef(f, path61)[0, 1] if sf > 0 else np.nan
        rows.append(row)

R = pd.DataFrame(rows)
R.to_csv(f'{OUT}/forecast_norms_rows.csv', index=False)
share = R.groupby(['margin', 'key']).mean(numeric_only=True)
S = R.groupby(['margin', 'key']).median(numeric_only=True)
for label in INPUTS.values():
    for norm in ('caught', 'timing'):
        S[f'{label}|{norm}'] = share[f'{label}|{norm}']
    S[f'{label}|recurrence'] = S[f'{label}|cycle'] / S.recurrence
    S.loc[~(S.recurrence < 700), f'{label}|recurrence'] = np.nan


def closeness(x):
    return np.abs(np.log(x.clip(lower=0.02)))


table = []
for norm, higher_better, closer_to_one in [('amplitude', False, True), ('recurrence', False, True), ('caught', True, False),
                                           ('timing', True, False), ('rmse', False, False)]:
    p, s = S[f'physics|{norm}'], S[f'savgol|{norm}']
    keep = p.notna() & s.notna()
    p, s = p[keep], s[keep]
    if closer_to_one:
        dp, ds = closeness(p), closeness(s)
        better, worse = (dp < ds).mean(), (dp > ds).mean()
        test = wilcoxon(dp, ds).pvalue
    else:
        better = ((p > s) if higher_better else (p < s)).mean()
        worse = ((p < s) if higher_better else (p > s)).mean()
        test = wilcoxon(p, s).pvalue
    factor = (lambda x: round(float(np.exp(closeness(x).median())), 2)) if closer_to_one else (lambda x: np.nan)
    table.append(dict(norm=norm, series=len(p), physics=round(p.median(), 2), savgol=round(s.median(), 2),
                      physics_factor=factor(p), savgol_factor=factor(s),
                      raw=round(S.loc[keep, f'raw|{norm}'].median(), 2), physics_better=round(better, 2),
                      physics_worse=round(worse, 2), p=float(f'{test:.2g}')))
table = pd.DataFrame(table)
table.to_csv(f'{OUT}/forecast_norms.csv', index=False)
print(table.to_string(index=False))

print('\nRMSE split (median over series, in units of the observed range squared)')
print(pd.DataFrame({label: [S[f'{label}|{c}'].median() for c in ('r', 'offset', 'amp_term', 'timing_term', 'amplitude')]
                    for label in INPUTS.values()}, index=['r', 'offset', 'amplitude term', 'timing term', 'amplitude']).round(3))

late = R[(R.days_before >= 50) & (R.days_before <= 90)].groupby(['margin', 'key']).mean(numeric_only=True)
print(f"release occurrence over all forecasts: physics {R['physics|caught'].mean():.2f} savgol {R['savgol|caught'].mean():.2f}, "
      f"timing {R['physics|timing'].mean():.2f} vs {R['savgol|timing'].mean():.2f}")
print(f"\nrelease timing, forecasts 50-90 d before: physics {late['physics|timing'].mean():.2f} "
      f"savgol {late['savgol|timing'].mean():.2f}")
for a, b in [('r2', 'snr'), ('r2', 'physics|path_corr'), ('cycles', 'physics|caught'), ('r2', 'physics|caught')]:
    rho, pv = spearmanr(S[a], S[b], nan_policy='omit')
    print(f'{a} vs {b}: rho {rho:+.2f} p {pv:.3g} ({S[[a, b]].dropna().shape[0]} series)')
