"""Download the GNSS series and clean them (Section 2.1, Text S2).

Daily positions come from NGL (IGS20) or, for Hikurangi, from GeoNet. Each series is the horizontal
component named by the last letter of its key in config/regions.json (E, W, N or S; east when there is
none). The linear trend and the annual and semiannual terms are removed (Text S2). For regions with
"offsets": true, the offsets at earthquakes and equipment changes in the NGL steps file and outliers
beyond five median absolute deviations of a 31-day running median are also removed.

    python -m gnss.download_clean [region ...]   -> data/<region>/clean/<key>_clean.csv
"""
import os
import sys
import time
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from physics_filter.series import DATA, regions

RAW = f'{DATA}/raw'
NGL = 'https://geodesy.unr.edu'
GEONET = 'https://tilde.geonet.org.nz/v4/data/gnss'
HEADERS = {'User-Agent': 'python-research-client'}
SIGNS = {'E': ('east', 1), 'W': ('east', -1), 'N': ('north', 1), 'S': ('north', -1)}


def download(url, path, headers=None):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    for _ in range(3):
        try:
            request = urllib.request.Request(url, headers={**HEADERS, **(headers or {})})
            data = urllib.request.urlopen(request, timeout=180).read()
            with open(path, 'wb') as f:
                f.write(data)
            return
        except Exception:
            time.sleep(5)
    raise RuntimeError(url)


def ngl(station):
    """Decimal year and east and north positions (mm) from an NGL tenv3 file."""
    path = f'{RAW}/{station}.tenv3'
    download(f'{NGL}/gps_timeseries/IGS20/tenv3/IGS20/{station}.tenv3', path)
    df = pd.read_csv(path, sep=r'\s+')
    t = df.iloc[:, 2].values.astype(float)
    east = (df.iloc[:, 7].values + df.iloc[:, 8].values) * 1000
    north = (df.iloc[:, 9].values + df.iloc[:, 10].values) * 1000
    return t, {'east': east, 'north': north}


def geonet(station, end):
    """Decimal year and east and north positions (mm) from the GeoNet Tilde service."""
    out = {}
    for aspect in ('east', 'north'):
        path = f'{RAW}/{station}_{aspect}.csv'
        last_day = pd.Timestamp('today').normalize() - pd.Timedelta(days=1)
        download(f'{GEONET}/{station}/displacement/-/1d/{aspect}/2000-01-01/{last_day:%Y-%m-%d}', path, {'Accept': 'text/csv'})
        df = pd.read_csv(path)
        stamp = pd.to_datetime(df.timestamp, utc=True)
        year_start = pd.to_datetime(stamp.dt.year.astype(str) + '-01-01', utc=True)
        next_year = pd.to_datetime((stamp.dt.year + 1).astype(str) + '-01-01', utc=True)
        t = (stamp.dt.year + (stamp - year_start) / (next_year - year_start)).values
        out[aspect] = pd.Series(df.value.values * 1000, index=t)
    t = out['east'].index.values
    return t, {'east': out['east'].values, 'north': out['north'].reindex(t).values}


def seasonal(t, a1, p1, a2, p2):
    return a1 * np.sin(2 * np.pi * t + p1) + a2 * np.sin(4 * np.pi * t + p2)


def clean_simple(t, y):
    """Remove the linear trend, then the annual and semiannual terms."""
    detrended = y - np.polyval(np.polyfit(t, y, 1), t)
    try:
        coef, _ = curve_fit(seasonal, t, detrended)
        return detrended - seasonal(t, *coef)
    except RuntimeError:
        return detrended


def read_steps():
    """Equipment changes and earthquakes per station from the NGL steps file."""
    download(f'{NGL}/NGLStationPages/steps.txt', f'{RAW}/steps.txt')
    steps = {}
    for line in open(f'{RAW}/steps.txt'):
        p = line.split()
        if len(p) < 3:
            continue
        try:
            date = datetime.strptime(p[1].title(), '%y%b%d')
            year = date.year + (date.timetuple().tm_yday - 0.5) / 365.25
            if p[2] == '1':
                steps.setdefault(p[0], []).append((year, 'equipment', 0.0))
            elif p[2] == '2' and len(p) >= 6 and float(p[4]) <= float(p[3]):
                steps.setdefault(p[0], []).append((year, 'earthquake', float(p[5])))
        except ValueError:
            continue
    return steps


def design(t, offsets, afterslip, tau):
    cols = [np.ones_like(t), t - t.mean(),
            np.sin(2 * np.pi * t), np.cos(2 * np.pi * t),
            np.sin(4 * np.pi * t), np.cos(4 * np.pi * t)]
    cols += [(t >= s).astype(float) for s in offsets]
    cols += [np.where(t > s, np.log1p(np.clip(t - s, 0, None) / tau), 0.0) for s in afterslip]
    return np.column_stack(cols)


def fit_offsets(t, y, steps):
    """Trend, seasonal terms and offsets; earthquake offsets are kept when larger than 3 mm and 3 x rms,
    with log afterslip for M >= 7.5."""
    def inside(s):
        return t[0] + 5 / 365.25 < s < t[-1] - 5 / 365.25

    quake_mag = {}
    for s, kind, mag in steps:
        if kind == 'earthquake' and inside(s):
            quake_mag[round(s, 3)] = max(mag, quake_mag.get(round(s, 3), 0))
    quakes = sorted(quake_mag)
    equipment = sorted({round(s, 3) for s, kind, _ in steps if kind == 'equipment' and inside(s)} - set(quakes))

    A = design(t, equipment + quakes, [], 1)
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    rms = np.std(y - A @ coef)
    kept = [s for s, offset in zip(quakes, coef[6 + len(equipment):]) if abs(offset) > max(3, 3 * rms)]
    large = [s for s in kept if quake_mag[s] >= 7.5]
    offsets = sorted(set(equipment + kept))

    best = None
    for tau in (np.geomspace(0.02, 2, 12) if large else [1]):
        A = design(t, offsets, large, tau)
        resid = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        rss = np.sum(resid ** 2)
        if best is None or rss < best[0]:
            best = (rss, resid)
    return best[1]


def clean_with_offsets(t, y, steps):
    y = y - y[0]
    resid = fit_offsets(t, y, steps)
    resid = resid - np.median(resid)
    dev = resid - pd.Series(resid).rolling(31, center=True, min_periods=5).median().values
    mad = np.nanmedian(np.abs(dev - np.nanmedian(dev)))
    ok = np.abs(dev) <= 5 * 1.4826 * mad
    return t[ok], fit_offsets(t[ok], y[ok], steps)


def main():
    os.makedirs(RAW, exist_ok=True)
    all_regions = regions()
    steps = None
    for region in (sys.argv[1:] or list(all_regions)):
        cfg = all_regions[region]['gnss']
        os.makedirs(f'{DATA}/{region}/clean', exist_ok=True)
        for key in all_regions[region]['coords']:
            station = key[:4]
            aspect, sign = SIGNS[key[4] if len(key) > 4 else 'E']
            t, positions = geonet(station, cfg['end']) if cfg['source'] == 'geonet' else ngl(station)
            y = sign * positions[aspect]
            keep = (t >= cfg.get('start', {}).get(station, -np.inf)) & (t <= cfg['end'] + 1e-6) & np.isfinite(y)
            t, y = t[keep], y[keep]
            if cfg.get('offsets'):
                if steps is None:
                    steps = read_steps()
                t, u = clean_with_offsets(t, y, steps.get(station, []))
                t = np.round(t, 4)
            else:
                u = clean_simple(t, y)
            pd.DataFrame({'Time': t, 'Disp_mm': u}).to_csv(f'{DATA}/{region}/clean/{key}_clean.csv', index=False)
            print(region, key, f'{t[0]:.2f}-{t[-1]:.2f}', len(t), 'days', flush=True)


if __name__ == '__main__':
    main()
