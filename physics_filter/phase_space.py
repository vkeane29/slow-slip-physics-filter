"""Phase spaces of every fitted series (Section 2.4, Text S5).

Delay embedding in three dimensions with the lag at the first minimum of the average mutual information,
rotated by PCA, for the physics fit, a Savitzky-Golay filter (31 days, third order) and the raw residuals.

    python -m physics_filter.phase_space [region ...]   -> results/phase/<region>_<key>.npz
"""
import glob
import os
import sys

import numpy as np
from scipy.signal import savgol_filter

from physics_filter.series import DAYS, RESULTS, regions


def daily(t, y):
    day = np.arange(t[0], t[-1], 1 / DAYS)
    ok = ~np.isnan(y)
    return day, np.interp(day, t[ok], y[ok])


def mutual_information(x, lag, bins=16):
    h, _, _ = np.histogram2d(x[:-lag], x[lag:], bins)
    p = h / h.sum()
    pa, pb = p.sum(1), p.sum(0)
    nz = p > 0
    return np.sum(p[nz] * np.log(p[nz] / np.outer(pa, pb)[nz]))


def first_ami_minimum(x, max_lag=200):
    """Embedding lag in days: the first local minimum of the average mutual information."""
    ami = np.array([mutual_information(x, lag) for lag in range(1, max_lag)])
    minima = np.where((ami[1:-1] < ami[:-2]) & (ami[1:-1] < ami[2:]))[0]
    return int(minima[0] + 2) if len(minima) else 100


def embed(x, lag, dim=3):
    """Delay vectors [x(t), x(t - lag), x(t - 2 lag)]."""
    n = len(x) - (dim - 1) * lag
    return np.column_stack([x[(dim - 1 - i) * lag:(dim - 1 - i) * lag + n] for i in range(dim)])


def principal_components(vectors):
    """PCA rotation, with each component signed to correlate positively with the first coordinate."""
    from sklearn.decomposition import PCA
    pcs = PCA(3).fit_transform(vectors)
    for i in range(3):
        if np.corrcoef(vectors[:, 0], pcs[:, i])[0, 1] < 0:
            pcs[:, i] *= -1
    return pcs


def main():
    os.makedirs(f'{RESULTS}/phase', exist_ok=True)
    for region in (sys.argv[1:] or list(regions())):
        for path in sorted(glob.glob(f'{RESULTS}/fits/{region}/*.npz')):
            name = f"{region}_{os.path.basename(path)[:-4]}".replace('@', '_')
            fit = np.load(path)
            day, raw = daily(fit['t'], fit['u'])
            _, physics = daily(fit['t'], fit['model'])
            saved = dict(t=day)
            for j, y in enumerate([physics, savgol_filter(raw, 31, 3), raw]):
                lag = first_ami_minimum(y)
                saved[f'R{j}'] = principal_components(embed(y, lag))
                saved[f'lag{j}'] = lag
            np.savez_compressed(f'{RESULTS}/phase/{name}.npz', **saved)
            print(name, flush=True)


if __name__ == '__main__':
    main()
