"""Rolling forecasts of the two most recent transitions of one series.

Forecasts start every 10 days from 100 days before each transition and run one year. They use a local
linear KNN map in the delay-embedded phase space (Text S8) of the physics fit, a Savitzky-Golay filter
and the raw residuals. There is no lookahead: closed segments keep their ensemble fit, and the open
segment is refitted at every start with as many runs as the main fit.

    python -m forecasting.forecast <region> <key>   -> results/forecasts/<region>_<key>.csv, results/forecasts/traj/*.npz
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from scipy.signal import savgol_filter
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors

from physics_filter.model import BOUNDS, misfit, simulate
from physics_filter.phase_space import first_ami_minimum
from physics_filter.series import DAYS, RESULTS, modes

warnings.filterwarnings('ignore')
HORIZON = int(1.0 * DAYS)
K_RANGE = np.arange(60, 200, 10)
VALIDATION = 10


def delay_vectors(x, dim, lag):
    n = len(x)
    vectors = np.zeros((n - (dim - 1) * lag, dim))
    for i in range(dim):
        vectors[:, i] = x[(dim - 1 - i) * lag: n - i * lag]
    return vectors


def local_step(state, neighbors, history, successors, k):
    """One step of the tricube-weighted local affine map fitted to the k nearest past states."""
    dist, idx = neighbors.kneighbors(state.reshape(1, -1), n_neighbors=k)
    d_max = dist[0].max() * 1.01 or 1e-6
    weights = np.diag((1 - (dist[0] / d_max) ** 3) ** 3)
    X = np.column_stack((history[idx[0]], np.ones(k)))
    ridge = Ridge(alpha=0.1, fit_intercept=False).fit(weights @ X, weights @ successors[idx[0]])
    return np.append(state, 1) @ ridge.coef_.T


def choose_k(vectors):
    """Number of neighbors with the smallest one-step error over the last 10 days."""
    if len(vectors) < VALIDATION + max(K_RANGE) + 2:
        return 60
    train, check = vectors[:-VALIDATION], vectors[-VALIDATION:]
    history, successors = train[:-1], train[1:]
    neighbors = NearestNeighbors(n_neighbors=max(K_RANGE)).fit(history)
    best_k, best_err = 60, np.inf
    for k in K_RANGE:
        errors = [(local_step(state, neighbors, history, successors, k)[0] - state[0]) ** 2 for state in check]
        rmse = np.sqrt(np.mean(errors))
        if rmse < best_err:
            best_err, best_k = rmse, k
    return best_k


def knn_forecast(vectors, steps, k):
    history, successors = vectors[:-1], vectors[1:]
    neighbors = NearestNeighbors(n_neighbors=k).fit(history)
    path = np.zeros((steps, vectors.shape[1]))
    state = vectors[-1]
    for i in range(steps):
        state = local_step(state, neighbors, history, successors, k)
        path[i] = state
    return path


def first_drop(t, y):
    dy = np.gradient(y)
    below = np.where(dy < np.mean(dy) - 2 * np.std(dy))[0]
    return t[below[0] if len(below) else np.argmin(dy)]


region, key = sys.argv[1], sys.argv[2]
out = f'{RESULTS}/forecasts'
os.makedirs(f'{out}/traj', exist_ok=True)

fit = np.load(f'{RESULTS}/fits/{region}/{key}.npz')
t, u, model, onsets = fit['t'], fit['u'], fit['model'], np.asarray(fit['onsets'])
n_runs = int(os.environ.get('OPEN_RUNS', fit['n_runs'] if 'n_runs' in fit else 3))
day = np.arange(t[0], t[-1], 1 / DAYS)
ok = ~np.isnan(u)
U = np.interp(day, t[ok], u[ok])
red, black = modes()


def physics_until(start):
    """Physics fit known at a start: closed segments from the ensemble fit, open segment refitted."""
    known = onsets[onsets <= start - 30 / DAYS]
    last = known[-1] if len(known) else t[0]
    fitted = ~np.isnan(model)
    closed = np.interp(day[day < last], t[fitted], model[fitted]) if last > t[0] else np.array([])
    m = (t >= last) & (t <= start) & ~np.isnan(u)
    level = closed[-1] if len(closed) else u[m][0]
    runs = []
    for seed in range(n_runs):
        res = differential_evolution(misfit, BOUNDS, args=(t[m], u[m] - level, red, black), popsize=15, tol=0.01, seed=seed)
        runs.append(simulate(t[m], red, black, res.x)[0] + level)
    open_segment = np.interp(day[(day >= last) & (day <= start)], t[m], np.mean(runs, 0))
    return np.concatenate([closed, open_segment]), last


rows = []
for T in [k for k in onsets[-2:] if k - t[0] > 3]:
    starts = T - np.arange(100, -1, -10) / DAYS
    i0 = np.searchsorted(day, starts[0])
    lags = {'physics model': first_ami_minimum(physics_until(starts[0])[0]),
            'Savitzky-Golay': first_ami_minimum(savgol_filter(U[:i0], 31, 3)),
            'raw': first_ami_minimum(U[:i0])}
    runs = {label: [] for label in lags}
    for start in starts:
        i = np.searchsorted(day, start)
        physics, last = physics_until(start)
        inputs = {'physics model': physics, 'Savitzky-Golay': savgol_filter(U[:i], 31, 3), 'raw': U[:i]}
        for label, x in inputs.items():
            vectors = delay_vectors(x, 3, lags[label])
            k = choose_k(vectors)
            path = knn_forecast(vectors, HORIZON, k)
            times = day[min(i, len(day) - 1)] + np.arange(1, HORIZON + 1) / DAYS
            predicted = first_drop(times, path[:, 0])
            runs[label].append(dict(x=x, P=path, tp=times, te=predicted))
            rows.append(dict(region=region, station=key, target=round(T, 4), series=label,
                             days_before=round((T - start) * DAYS), lag=lags[label], k=k,
                             predicted=round(predicted, 4), error_days=round((predicted - T) * DAYS, 1),
                             last_known_transition=round(last, 4)))
        print(region, key, f'T {T:.3f}', f'{(T - start) * DAYS:.0f} d before', flush=True)

    saved = dict(T=T, starts=starts, g=day, U=U)
    for j, label in enumerate(lags):
        r = runs[label]
        saved[f'lag{j}'] = lags[label]
        saved[f'P{j}'] = np.stack([x['P'] for x in r])
        saved[f'tp{j}'] = np.stack([x['tp'] for x in r])
        saved[f'te{j}'] = np.array([x['te'] for x in r])
        saved[f'xlast{j}'] = r[-1]['x']
        saved[f'stub{j}'] = np.stack([np.pad(x['x'][-30:], (30 - len(x['x'][-30:]), 0), constant_values=np.nan) for x in r])
    np.savez_compressed(f'{out}/traj/{region}_{key}_T{T:.2f}.npz', **saved)

pd.DataFrame(rows).to_csv(f'{out}/{region}_{key}.csv', index=False)
print('done', region, key, flush=True)
