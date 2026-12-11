"""Overfitting controls (Text S6, Table S7): the same fit at the GNSS-picked transitions (seed 0) and at
random transitions (seeds 1-5).

shared:   one set of the seven physics parameters for the whole record and one level per segment
segments: the main fit, with parameters per segment (three runs)

    python -m paper_tests.filter.controls shared|segments <region> <key> <seed>   -> results/paper/controls/<kind>/<region>/<key>_<seed>.npz
    python -m paper_tests.filter.controls summary                                -> results/paper/shared_control.csv, segments_control.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from physics_filter.fit import fit_segments
from physics_filter.model import BOUNDS, simulate
from physics_filter.series import DAYS, excluded, modes
from paper_tests.tools import MARGINS, OUT, fits

CONTROLS = f'{OUT}/controls'


def random_transitions(t, n, seed):
    """n random times at least 60 days apart and 60 days from the ends of the record."""
    rng = np.random.default_rng(seed)
    while True:
        times = np.sort(rng.uniform(t[0] + 60 / DAYS, t[-1] - 60 / DAYS, n))
        if n < 2 or np.diff(times).min() > 60 / DAYS:
            return times


def shared_fit(t, u, onsets, red, black):
    """One parameter vector for every segment; each segment restarts at its transition with its own mean level.

    The optimization uses every fifth day, R2 uses all days. Also returns R2 of the segment levels alone.
    """
    bounds = sorted(set([t[0]] + list(onsets) + [t[-1]]))
    segments = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = np.where((t >= a) & (t < b) if b < t[-1] else (t >= a) & (t <= b))[0]
        if len(idx) >= 5:
            segments.append((idx, idx[::5]))

    def model(params, subsample):
        out = []
        for idx, sub in segments:
            use = sub if subsample else idx
            shape = simulate(t[use], red, black, params)[0] - simulate(t[idx[:1]], red, black, params)[0][0]
            out.append(shape + np.mean(u[use] - shape))
        return out

    def cost(params):
        return np.mean(np.concatenate([(m - u[sub]) ** 2 for m, (_, sub) in zip(model(params, True), segments)]))

    res = differential_evolution(cost, BOUNDS, popsize=15, tol=0.01, seed=1, maxiter=400)
    used = np.concatenate([idx for idx, _ in segments])
    fitted = np.full(len(t), np.nan)
    levels = fitted.copy()
    fitted[used] = np.concatenate(model(res.x, False))
    levels[used] = np.concatenate([np.full(len(idx), u[idx].mean()) for idx, _ in segments])
    ok = ~np.isnan(fitted)
    total = np.sum((u[ok] - u[ok].mean()) ** 2)
    return dict(model=fitted, params=res.x, nseg=len(segments),
                r2=1 - np.sum((u[ok] - fitted[ok]) ** 2) / total,
                r2_levels=1 - np.sum((u[ok] - levels[ok]) ** 2) / total)


def summary(kind):
    rows = []
    for picked_path in sorted(glob.glob(f'{CONTROLS}/{kind}/*/*_0.npz')):
        region = picked_path.split('/')[-2]
        key = os.path.basename(picked_path)[:-len('_0.npz')]
        if excluded(region, key):
            continue
        picked = np.load(picked_path)
        for random_path in sorted(glob.glob(picked_path[:-len('_0.npz')] + '_[1-9].npz')):
            random = np.load(random_path)
            rows.append(dict(margin=MARGINS[region][0], depth=MARGINS[region][1], key=key, seed=int(random_path[-5]),
                             r2_picked=float(picked['r2']), r2_random=float(random['r2']),
                             levels_picked=float(picked['r2_levels']) if 'r2_levels' in picked else np.nan,
                             levels_random=float(random['r2_levels']) if 'r2_levels' in random else np.nan))
    comparisons = pd.DataFrame(rows)
    comparisons['picked_better'] = comparisons.r2_picked > comparisons.r2_random
    comparisons.to_csv(f'{OUT}/{kind}_control.csv', index=False)

    per_series = comparisons.groupby(['margin', 'key']).agg(
        r2_picked=('r2_picked', 'first'), r2_random=('r2_random', 'median'),
        levels_picked=('levels_picked', 'first'), levels_random=('levels_random', 'median'),
        picked_better=('picked_better', 'mean')).reset_index()
    per_margin = per_series.groupby('margin').agg(
        series=('key', 'size'), r2_picked=('r2_picked', 'median'), r2_random=('r2_random', 'median'),
        picked_better=('picked_better', 'mean')).round(2)
    adds_picked = (per_series.r2_picked - per_series.levels_picked).median()
    adds_random = (per_series.r2_random - per_series.levels_random).median()
    print(kind)
    print(per_margin.to_string())
    print(f'all: {len(per_series)} series, picked better in {100 * comparisons.picked_better.mean():.0f}% of comparisons, '
          f'median R2 {per_series.r2_picked.median():.2f} vs {per_series.r2_random.median():.2f}, '
          f'physics adds {adds_picked:.2f} vs {adds_random:.2f}')


if __name__ == '__main__':
    if sys.argv[1] == 'summary':
        for kind in ('shared', 'segments'):
            if glob.glob(f'{CONTROLS}/{kind}/*/*_0.npz'):
                summary(kind)
        sys.exit()

    kind, region, key, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    f = next(f for f in fits(region) if f['key'] == key)
    t, u = f['t'], f['u']
    onsets = f['onsets'] if seed == 0 else random_transitions(t, len(f['onsets']), seed)
    red, black = modes()
    if kind == 'shared':
        result = shared_fit(t, u, onsets, red, black)
    else:
        model, _, params, _, r2 = fit_segments(t, u, onsets, 3, red, black)
        result = dict(model=model, params=params, r2=r2)
    os.makedirs(f'{CONTROLS}/{kind}/{region}', exist_ok=True)
    np.savez(f'{CONTROLS}/{kind}/{region}/{key}_{seed}.npz', t=t, u=u, transitions=onsets, **result)
    print(kind, region, key, seed, f"R2 {result['r2']:.3f}", flush=True)
