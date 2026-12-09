"""Earthquake rates during slow slip releases (Tables S8-S10 and the Hikurangi slow slip patch).

    python -m paper_tests.seismicity.rates   -> results/paper/brittle_rates.csv, depth_rates.csv, boso_patch.csv, hikurangi_patch.csv
"""
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from physics_filter.series import series
from physics_filter.transitions import transitions
from paper_tests.tools import (CATALOGS, MARGINS, OUT, catalog, completeness, decluster, fits, nearest_station,
                               rate, select, windows)

BOSO_PATCH = (34.8, 35.6, 140.2, 141.0, 10, 35)
DEPTH_BINS = [(0, 15), (15, 30), (30, 50), (50, 100)]


def brittle_rates():
    """Near-station brittle earthquakes at Mc and Mc + 0.5, the Boso patch, and Manta within 30 days of a transition."""
    rows = []
    for region, (name, _) in MARGINS.items():
        fit_list = fits(region)
        for above_mc in (0.0, 0.5):
            quakes, m_min = select(catalog(region), fit_list, above_mc=above_mc)
            rows.append(dict(margin=name, target='near-station', Mmin=round(m_min, 1), **rate(windows(fit_list), quakes)))
        if region == 'boso':
            for above_mc in (0.0, 0.5):
                quakes, m_min = select(catalog(region), fit_list, above_mc=above_mc, box=BOSO_PATCH)
                rows.append(dict(margin=name, target='slow slip patch', Mmin=round(m_min, 1), **rate(windows(fit_list), quakes)))
        if region == 'ecuador':
            quakes, m_min = select(catalog(region), fit_list)
            rows.append(dict(margin=name, target='near-station, within 30 d of a transition', Mmin=round(m_min, 1),
                             **rate(windows(fit_list, days_around=30), quakes)))
        print(pd.DataFrame(rows[-3:]).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(f'{OUT}/brittle_rates.csv', index=False)


def depth_rates():
    """Rates by hypocentral depth within 100 km of the nearest station, plus Bungo low-frequency events."""
    rows = []
    runs = [(region, '1') for region in MARGINS] + [('bungo', '5')]
    for region, event_type in runs:
        fit_list = fits(region)
        quakes = nearest_station(catalog(region, event_type), fit_list)
        quakes = quakes[quakes.dist <= 150]
        m_min = max(completeness(quakes.mag.values), quakes.mag.min())
        quakes = decluster(quakes[quakes.mag >= m_min - 1e-9])
        masks = windows(fit_list)
        name = MARGINS[region][0] + (' LFE' if event_type == '5' else '')
        for top, bottom in DEPTH_BINS:
            q = quakes[(quakes.depth >= top) & (quakes.depth < bottom) & (quakes.dist <= 100)]
            if len(q):
                rows.append(dict(margin=name, Mc=round(m_min, 1), depth=f'{top}-{bottom}', **rate(masks, q)))
        print(pd.DataFrame(rows[-4:]).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(f'{OUT}/depth_rates.csv', index=False)


def boso_patch():
    """Boso slow slip patch before and after 2011, for threshold fractions 0.2 to 0.5."""
    all_series = series('boso')
    stations = [dict(st=s['st'], coords=s['coords'], t=s['t'], onsets=None) for s in all_series]
    lat_lo, lat_hi, lon_lo, lon_hi, top, bottom = BOSO_PATCH
    quakes = nearest_station(catalog('boso'), stations)
    quakes = quakes[quakes.latitude.between(lat_lo, lat_hi) & quakes.longitude.between(lon_lo, lon_hi) & quakes.depth.between(top, bottom)]
    rows = []
    for m_min in (completeness(quakes.mag.values), 2.5):
        q = decluster(quakes[quakes.mag >= m_min - 1e-9])
        for frac in (0.20, 0.30, 0.40, 0.50):
            masks = windows(stations, releases=[transitions(s['t'], s['u'], frac)[1] for s in all_series])
            for period, subset in [('all', q), ('pre-2011', q[q.t_dec < 2011.19]), ('post-2011', q[q.t_dec > 2011.44])]:
                rows.append(dict(Mmin=round(m_min, 1), frac=frac, period=period, **rate(masks, subset, 2000)))
        print(pd.DataFrame(rows[-12:]).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(f'{OUT}/boso_patch.csv', index=False)


def hikurangi_patch():
    """Hikurangi earthquakes within 10 km of the Slab2 interface where it is 5-20 km deep."""
    slab = np.load(f'{CATALOGS}/slab2_ker.npz')
    slab_depth = RegularGridInterpolator((slab['y'], slab['x']), -slab['z'], bounds_error=False, fill_value=np.nan)
    fit_list = fits('nz')
    quakes = catalog('nz')
    quakes = nearest_station(decluster(quakes[quakes.mag >= 3.0]), fit_list)
    lon360 = np.where(quakes.longitude.values < 0, quakes.longitude.values + 360, quakes.longitude.values)
    quakes['slab'] = slab_depth(np.column_stack([quakes.latitude.values, lon360]))
    quakes = quakes[((quakes.depth - quakes.slab).abs() <= 10) & quakes.slab.between(5, 20) & (quakes.dist <= 300)]
    rows = [dict(Mmin=m, **rate(windows(fit_list), quakes[quakes.mag >= m], 2000)) for m in (3.0, 3.5, 4.0, 4.5, 5.0)]
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(f'{OUT}/hikurangi_patch.csv', index=False)


if __name__ == '__main__':
    brittle_rates()
    depth_rates()
    boso_patch()
    hikurangi_patch()
