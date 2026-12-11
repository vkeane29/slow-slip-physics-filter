"""How precisely does the fit lock onto the picked transitions? The shared-parameter control (Text S6) refitted with
every transition moved by a random amount of up to +-J days (J = 15, 30, 60, 120, 240, three draws each), keeping the
number and order of the transitions. A fit that depends on the real resets should lose R2 as J grows.

    python -m paper_tests.filter.jitter [workers=8]   -> results/paper/jitter.csv
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from paper_tests.filter.controls import shared_fit
from paper_tests.tools import MARGINS, OUT, fits
from physics_filter.series import DAYS, modes

JITTER = [15, 30, 60, 120, 240]
SEEDS = [1, 2, 3]


def moved(t, onsets, days, seed):
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        new = np.sort(onsets + rng.uniform(-days, days, len(onsets)) / DAYS)
        inside = (new > t[0] + 30 / DAYS) & (new < t[-1] - 30 / DAYS)
        if inside.all() and (len(new) < 2 or np.diff(new).min() > 30 / DAYS):
            return new
    return None


def run(job):
    region, key, days, seed = job
    f = next(f for f in fits(region) if f['key'] == key)
    red, black = modes()
    onsets = f['onsets'] if days == 0 else moved(f['t'], f['onsets'], days, seed=1000 * seed + days)
    if onsets is None:
        return dict(region=region, key=key, jitter=days, seed=seed, r2=np.nan)
    r = shared_fit(f['t'], f['u'], onsets, red, black)
    print(region, key, days, seed, round(r['r2'], 3), flush=True)
    return dict(region=region, key=key, jitter=days, seed=seed, r2=r['r2'], r2_levels=r['r2_levels'])


if __name__ == '__main__':
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = [(r, f['key'], j, seed) for r in MARGINS if r != 'cascadia' for f in fits(r) if len(f['onsets']) >= 2
            for j, seed in [(0, 0)] + [(j, s) for j in JITTER for s in SEEDS]]
    with Pool(workers) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    R = pd.DataFrame(rows)
    R['margin'] = R.region.map(lambda r: MARGINS[r][0])
    R.round(4).to_csv(f'{OUT}/jitter.csv', index=False)
    P = R.pivot_table(index=['margin', 'key'], columns='jitter', values='r2', aggfunc='median')
    print('median R2 by jitter (days):')
    print(P.median().round(3).to_string())
    print('share of jittered fits that the picked transitions beat, by jitter:')
    picked = R[R.jitter == 0].set_index('key').r2
    J = R[R.jitter > 0].assign(beaten=lambda x: picked.reindex(x.key).values > x.r2)
    print(J.groupby('jitter').beaten.mean().round(2).to_string())
    print(P.groupby('margin').median().round(2).to_string())
