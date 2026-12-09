"""Noise statistics and spectral index kappa (Table S3).

    python -m paper_tests.filter.noise   -> results/paper/noise.csv, noise_by_margin.csv
"""
import numpy as np
import pandas as pd
from scipy.signal import lombscargle

from paper_tests.tools import MARGINS, OUT, fits


def spectral_index(t, x):
    """Negative slope of the Lomb-Scargle power spectrum in log-log space."""
    freq = np.linspace(1 / (t.max() - t.min()), 182, 1000)
    power = lombscargle(t, x - x.mean(), 2 * np.pi * freq, normalize=True)
    return -np.polyfit(np.log(freq), np.log(power), 1)[0]


rows = []
for region, (name, _) in MARGINS.items():
    for f in fits(region):
        t, u, model = f['t'], f['u'], f['model']
        rows.append(dict(margin=name, key=f['key'], years=t[-1] - t[0],
                         rms=np.sqrt(np.mean((u - u.mean()) ** 2)),
                         resid_rms=np.sqrt(np.mean((u - model) ** 2)),
                         kappa=spectral_index(t, u)))
per_series = pd.DataFrame(rows).round(2)
per_series.to_csv(f'{OUT}/noise.csv', index=False)

by_margin = per_series.groupby('margin', sort=False).agg(
    series=('key', 'size'), years=('years', 'median'), rms=('rms', 'median'), resid_rms=('resid_rms', 'median'),
    kappa_min=('kappa', 'min'), kappa_median=('kappa', 'median'), kappa_max=('kappa', 'max')).round(2)
by_margin.to_csv(f'{OUT}/noise_by_margin.csv')
print(by_margin.to_string())
print('all series: kappa', per_series.kappa.min(), per_series.kappa.median(), per_series.kappa.max())
