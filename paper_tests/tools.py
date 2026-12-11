"""Helpers for the paper tests: the eleven margins, saved fits, catalogs, declustering and release-window rates."""
import glob
import os

import numpy as np
import pandas as pd

from physics_filter.series import DATA, DAYS, RESULTS, excluded, regions

CATALOGS = f'{DATA}/catalogs'
OUT = f'{RESULTS}/paper'
os.makedirs(OUT, exist_ok=True)

MARGINS = {
    'cascadia': ('Cascadia', 'deep'),
    'nz': ('Hikurangi', 'shallow'),
    'nz_south': ('Kapiti/Manawatu', 'deep'),
    'boso': ('Boso', 'shallow'),
    'bungo': ('Bungo Channel', 'deep'),
    'yaeyama': ('Yaeyama', 'deep'),
    'cook_inlet': ('Cook Inlet', 'deep'),
    'nicoya': ('Nicoya', 'shallow'),
    'guerrero': ('Guerrero', 'deep'),
    'oaxaca': ('Oaxaca', 'deep'),
    'ecuador': ('Manta', 'shallow'),
}


def fits(region):
    """Saved two-mode fits of a region (results/fits), one dict per series."""
    coords = regions()[region]['coords']
    out = []
    for path in sorted(glob.glob(f'{RESULTS}/fits/{region}/*.npz')):
        z = np.load(path)
        key = os.path.basename(path)[:-4]
        if excluded(region, key):
            continue
        station = key.split('@')[0]
        out.append(dict(key=key, st=station, coords=tuple(coords[station]), t=z['t'], u=z['u'], model=z['model'],
                        phi=np.nanmean(z['phi'], 0), onsets=np.sort(z['onsets']), releases=z['releases'], r2=float(z['r2'])))
    return out


def catalog(name, event_type='1'):
    """Earthquake catalog of a region. JMA catalogs keep one event type (1 natural, 5 low-frequency)."""
    df = pd.read_csv(f"{CATALOGS}/{'nz' if name == 'nz_south' else name}.csv")
    if 'sub' in df:
        df = df[df['sub'].astype(str) == event_type]
    return df


def distance_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat, dlon = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def completeness(mags):
    """Maximum-curvature magnitude of completeness plus 0.2."""
    values, counts = np.unique(np.round(mags[np.isfinite(mags)], 1), return_counts=True)
    return float(values[np.argmax(counts)] + 0.2)


def decluster(df):
    """Gardner-Knopoff declustering."""
    df = df.sort_values('mag', ascending=False).reset_index(drop=True)
    t, lat, lon, mag = df.t_dec.values, df.latitude.values, df.longitude.values, df.mag.values
    keep = np.ones(len(df), bool)
    for i in range(len(df)):
        if not keep[i]:
            continue
        radius = 10 ** (0.1238 * mag[i] + 0.983)
        if mag[i] >= 6.5:
            window = 10 ** (0.032 * mag[i] + 2.7389) / DAYS
        else:
            window = 10 ** (0.5409 * mag[i] - 0.547) / DAYS
        near = np.where(keep & (np.abs(t - t[i]) <= window) & (mag <= mag[i]))[0]
        near = near[near != i]
        if len(near):
            keep[near[distance_km(lat[i], lon[i], lat[near], lon[near]) <= radius]] = False
    return df[keep].sort_values('t_dec')


def nearest_station(df, fit_list):
    """Add the nearest station and its distance to each earthquake."""
    stations = list(dict.fromkeys(f['st'] for f in fit_list))
    coords = {f['st']: f['coords'] for f in fit_list}
    dist = np.array([distance_km(df.latitude.values, df.longitude.values, *coords[s]) for s in stations])
    df = df.copy()
    df['dist'] = dist.min(0)
    df['st'] = np.array(stations)[dist.argmin(0)]
    return df


def select(df, fit_list, max_km=50, max_depth=30, above_mc=0.0, box=None):
    """Declustered earthquakes near the stations (or inside a lat/lon/depth box) above the completeness magnitude."""
    df = nearest_station(df, fit_list)
    if box:
        df = df[df.latitude.between(box[0], box[1]) & df.longitude.between(box[2], box[3]) & df.depth.between(box[4], box[5])]
    else:
        df = df[(df.dist <= max_km) & (df.depth < max_depth)]
    m_min = max(completeness(df.mag.values), df.mag.min()) + above_mc
    return decluster(df[df.mag >= m_min - 1e-9]), m_min


def windows(fit_list, days_around=None, releases=None):
    """Daily masks of the release windows (onset to trough, at least 10 days), or of +-days_around each onset."""
    out = []
    for i, f in enumerate(fit_list):
        day = np.arange(f['t'][0], f['t'][-1], 1 / DAYS)
        mask = np.zeros(len(day), bool)
        if days_around is None:
            for a, b in (releases[i] if releases is not None else f['releases']):
                mask |= (day >= a) & (day <= max(b, a + 10 / DAYS))
        else:
            for k in f['onsets']:
                mask |= np.abs(day - k) <= days_around / DAYS
        out.append((f['st'], day, mask))
    return out


def rate(masks, quakes, n_lags=1000, seed=0):
    """Rate ratio inside/outside the windows, with p from shifting every window of the margin by one random circular lag."""
    rng = np.random.default_rng(seed)
    days_of_quakes = []
    for station, day, mask in masks:
        q = quakes[(quakes.st == station) & (quakes.t_dec >= day[0]) & (quakes.t_dec <= day[-1])].t_dec.values
        days_of_quakes.append(np.searchsorted(day, q).clip(0, len(day) - 1))

    def counts(lag):
        observed = expected = 0.0
        for (_, _, mask), idx in zip(masks, days_of_quakes):
            if len(idx):
                observed += np.roll(mask, int(lag * len(mask)))[idx].sum()
                expected += mask.mean() * len(idx)
        return observed, expected

    observed, expected = counts(0.0)
    null = np.array([np.divide(*counts(rng.uniform())) for _ in range(n_lags)])
    ratio = observed / expected if expected else np.nan
    return dict(quakes=int(sum(len(i) for i in days_of_quakes)), inside=int(observed), expected=round(expected, 1),
                ratio=round(ratio, 2) if expected else np.nan,
                p=round(float(np.mean(null >= ratio)), 4) if expected else np.nan)
