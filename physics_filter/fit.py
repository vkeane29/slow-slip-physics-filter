"""Two-mode fit of one series, refitted in every segment between the GNSS-picked transitions (Section 2.2).

    python -m physics_filter.fit <region> <key> [runs=15]   -> results/fits/<region>/<key>.npz
"""
import os
import sys

import numpy as np
from scipy.optimize import differential_evolution

from physics_filter.model import BOUNDS, misfit, simulate
from physics_filter.series import RESULTS, modes, series, threshold
from physics_filter.transitions import transitions


def fit_segments(t, u, onsets, n_runs, red, black):
    """Fit the two-mode model in every segment between transitions, n_runs Differential Evolution runs averaged.

    Each segment starts from the end of the previous one. Returns the mean model, phi and parameters
    of every run, the segment boundaries and R2 of the mean model.
    """
    bounds = sorted(set([t[0]] + list(onsets) + [t[-1]]))
    models, phis, params = [], [], []
    for seed in range(n_runs):
        level = u[0]
        model = np.full(len(t), np.nan)
        phi = np.full(len(t), np.nan)
        run_params = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            m = (t >= a) & (t < b) if b < t[-1] else (t >= a) & (t <= b)
            if m.sum() < 2:
                run_params.append([np.nan] * 7)
                continue
            res = differential_evolution(misfit, BOUNDS, args=(t[m], u[m] - level, red, black),
                                         popsize=15, tol=0.01, seed=seed)
            seg_model, seg_phi = simulate(t[m], red, black, res.x)
            model[m] = seg_model + level
            phi[m] = seg_phi
            level = model[m][-1]
            run_params.append(res.x)
        models.append(model)
        phis.append(phi)
        params.append(run_params)
    mean = np.array(models).mean(0)
    ok = ~np.isnan(mean)
    r2 = 1 - np.sum((u[ok] - mean[ok]) ** 2) / np.sum((u[ok] - u[ok].mean()) ** 2)
    return mean, np.array(phis), np.array(params), np.array(bounds), r2


def main():
    region, key = sys.argv[1], sys.argv[2]
    n_runs = int(sys.argv[3]) if len(sys.argv) > 3 else 15
    frac = threshold(region)
    s = next(s for s in series(region) if s['key'] == key)
    t, u = s['t'], s['u']
    onsets, windows, X = transitions(t, u, frac)
    red, black = modes()
    model, phi, params, bounds, r2 = fit_segments(t, u, onsets, n_runs, red, black)
    os.makedirs(f'{RESULTS}/fits/{region}', exist_ok=True)
    np.savez(f'{RESULTS}/fits/{region}/{key}.npz', t=t, u=u, model=model, phi=phi, params=params,
             boundaries=bounds, onsets=onsets, releases=np.array(windows), X=X, frac=frac, r2=r2, n_runs=n_runs)
    print(region, key, f'f = {frac}', len(onsets), 'transitions', f'R2 {r2:.3f}', flush=True)


if __name__ == '__main__':
    main()
