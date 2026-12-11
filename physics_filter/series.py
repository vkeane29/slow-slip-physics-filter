"""Paths, region settings and the GNSS series of each region."""
import glob
import json
import os

import numpy as np
import pandas as pd

from physics_filter.model import load_mode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
RESULTS = os.path.join(ROOT, 'results')
CONFIG = os.path.join(ROOT, 'config')
MODES = os.path.join(ROOT, 'physics_filter', 'modes')
DAYS = 365.25


def regions():
    with open(f'{CONFIG}/regions.json') as f:
        return json.load(f)


def thresholds():
    path = f'{CONFIG}/thresholds.json'
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def excluded(region, key):
    """Stations left out of a region in config/regions.json ('exclude')."""
    return key.split('@')[0] in regions()[region].get('exclude', [])


def threshold(region):
    """Plateau fraction of a region, or 0.20 where the median interval never levels off."""
    return thresholds().get(region) or 0.20


def modes():
    red = load_mode(f'{MODES}/epsdot_Gr1.1e-06_GISB_big.mat')
    black = load_mode(f'{MODES}/epsdot_Gr2.5e-06_GISB_small.mat')
    return red, black


def load_clean(path, sign=-1):
    df = pd.read_csv(path)
    t = df.iloc[:, 0].values
    u = sign * df.iloc[:, 1].values
    u = u - u[0]
    return t, u - np.polyval(np.polyfit(t, u, 1), t)


def remove_seasonal(t, u, t_eq, postseismic):
    """Remove trend, annual and semiannual terms, plus log afterslip after a great earthquake."""
    best_rss, best_resid = None, None
    for tau in (np.geomspace(0.02, 2, 15) if postseismic else [1]):
        cols = [np.ones_like(t), t - t.mean(),
                np.sin(2 * np.pi * t), np.cos(2 * np.pi * t),
                np.sin(4 * np.pi * t), np.cos(4 * np.pi * t)]
        if postseismic:
            cols.append(np.log1p((t - t_eq) / tau))
        A = np.column_stack(cols)
        coef = np.linalg.lstsq(A, u, rcond=None)[0]
        resid = u - A @ coef
        rss = np.sum(resid ** 2)
        if best_rss is None or rss < best_rss:
            best_rss, best_resid = rss, resid
    return best_resid


def series(region):
    """All series of a region. Records with split_at give a 'pre' and a 'post' series per station."""
    cfg = regions()[region]
    out = []
    for path in sorted(glob.glob(f'{DATA}/{region}/clean/*_clean.csv')):
        station = os.path.basename(path)[:-len('_clean.csv')]
        if excluded(region, station):
            continue
        t, u = load_clean(path, cfg.get('sign', -1))
        coords = tuple(cfg['coords'][station])
        t_eq = cfg.get('split_at')
        if not t_eq:
            out.append(dict(key=station, st=station, t=t, u=u, coords=coords))
            continue
        for part, mask, post in [('pre', t < t_eq - 1 / DAYS, False), ('post', t > t_eq + 0.25, True)]:
            if mask.sum() >= 730:
                u_part = remove_seasonal(t[mask], u[mask], t_eq, post)
                out.append(dict(key=f'{station}@{part}', st=station, t=t[mask], u=u_part, coords=coords))
    return out
