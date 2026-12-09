"""Download the earthquake, tremor and slab catalogs used by the paper tests into data/catalogs/.

Earthquake files have columns t_dec, latitude, longitude, depth, mag (and sub for JMA: 1 natural,
5 low-frequency). Sources: GeoNet (Hikurangi, Kapiti/Manawatu), USGS ComCat, the JMA unified hypocenter
catalog, ISC (Manta), PNSN tremor (Cascadia), Slab2 (Kermadec) and the PB2002 plate boundaries.
Files already present are kept.

    python -m paper_tests.seismicity.catalogs
"""
import io
import os
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from physics_filter.series import regions
from paper_tests.tools import CATALOGS, distance_km

HEADERS = {'User-Agent': 'python-research-client'}
END_YEAR = 2027
COMCAT = 'https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&orderby=time-asc&limit=20000'
GEONET = 'https://service.geonet.org.nz/fdsnws/event/1/query?format=text&minmagnitude=3'
ISC = 'http://www.isc.ac.uk/fdsnws/event/1/query?format=text&latitude=-1.0&longitude=-80.6&maxradius=2.7&minmagnitude=2.5'
JMA = 'https://www.data.jma.go.jp/eqev/data/bulletin/data/hypo'
PNSN = 'https://tremorapi.pnsn.org/api/v3.0/events?format=csv'
SLAB2 = ('https://www.sciencebase.gov/catalog/file/get/5aa318e1e4b0b1c392ea3f10'
         '?f=__disk__01%2Fb6%2Ff7%2F01b6f7842985489f92723e43140d07039c89f049')
PB2002 = 'https://raw.githubusercontent.com/fraxen/tectonicplates/master/original/PB2002_steps.dat.txt'
JMA_BOXES = {'boso': (34.2, 36.2, 139.2, 141.2), 'bungo': (32.0, 34.4, 131.2, 133.8), 'yaeyama': (22.8, 25.8, 122.2, 125.8)}
COLUMNS = ['t_dec', 'latitude', 'longitude', 'depth', 'mag']


def fetch(url):
    for _ in range(3):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=180).read()
        except Exception:
            time.sleep(5)
    raise RuntimeError(url)


def decimal_year(times):
    d = pd.to_datetime(times, utc=True, errors='coerce')
    return d.dt.year + (d.dt.dayofyear - 1 + d.dt.hour / 24 + d.dt.minute / 1440) / 365.25


def save(df, name):
    cols = COLUMNS + (['sub'] if 'sub' in df else [])
    df = df[cols].dropna(subset=COLUMNS).drop_duplicates().sort_values('t_dec')
    df.to_csv(f'{CATALOGS}/{name}.csv', index=False)
    print(name, len(df), flush=True)


def station_coords(region_names):
    return np.array([c for r in region_names for c in regions()[r]['coords'].values()])


def near_stations(df, region_names, km):
    coords = station_coords(region_names)
    dist = np.min([distance_km(df.latitude.values, df.longitude.values, lat, lon) for lat, lon in coords], 0)
    return df[dist <= km]


def search_circle(region_names, km):
    """Center of the stations and a radius that covers every station plus km."""
    coords = station_coords(region_names)
    lat, lon = coords.mean(0)
    return lat, lon, km + max(distance_km(lat, lon, a, b) for a, b in coords) + 5


def fdsn_text(data):
    df = pd.read_csv(io.BytesIO(data), sep='|')
    df.columns = [c.strip().lstrip('#') for c in df.columns]
    df = df.rename(columns={'Latitude': 'latitude', 'Longitude': 'longitude', 'Depth/km': 'depth', 'Magnitude': 'mag'})
    df['t_dec'] = decimal_year(df.Time)
    return df


def comcat(query, first_year):
    parts = [pd.read_csv(io.BytesIO(fetch(f'{COMCAT}&starttime={y}-01-01&endtime={y + 1}-01-01&{query}')))
             for y in range(first_year, END_YEAR)]
    df = pd.concat([p for p in parts if len(p)])
    df['t_dec'] = decimal_year(df.time)
    return df


def comcat_circle(lat, lon, radius, m_min, first_year):
    return comcat(f'latitude={lat:.4f}&longitude={lon:.4f}&maxradiuskm={radius:.0f}&minmagnitude={m_min}', first_year)


def jma_line(line):
    """One hypocenter record of the JMA fixed-width format."""
    def number(s, scale=1.0):
        return float(s) * scale if s.strip().lstrip('-').isdigit() else np.nan

    def magnitude(s):
        s = s.strip()
        if not s:
            return np.nan
        if s[0] == '-':
            return -int(s[1]) / 10
        if s[0] in 'ABC':
            return -({'A': 1, 'B': 2, 'C': 3}[s[0]] + int(s[1]) / 10)
        return int(s) / 10

    year = int(line[1:5])
    day_of_year = pd.Timestamp(year, int(line[5:7]), int(line[7:9])).dayofyear
    t = year + (day_of_year - 1 + int(line[9:11]) / 24 + int(line[11:13]) / 1440) / 365.25
    lat = int(line[21:24]) + number(line[24:28], 0.01) / 60
    lon = int(line[32:36]) + number(line[36:40], 0.01) / 60
    depth_field = line[44:49]
    depth = number(depth_field, 0.01) if depth_field[3:].strip() else number(depth_field[:3])
    return t, lat, lon, depth, magnitude(line[52:54]), line[60]


def have(name):
    return os.path.exists(f'{CATALOGS}/{name}')


def main():
    os.makedirs(CATALOGS, exist_ok=True)

    if not have('nz.csv'):
        lat, lon, radius = search_circle(['nz', 'nz_south'], 300)
        parts = [fdsn_text(fetch(f'{GEONET}&starttime={y}-01-01&endtime={y + 1}-01-01'
                                 f'&latitude={lat:.4f}&longitude={lon:.4f}&maxradius={radius / 111.2:.3f}'))
                 for y in range(2002, END_YEAR)]
        save(near_stations(pd.concat(parts), ['nz', 'nz_south'], 300), 'nz')

    if not have('nz_usgs_m5.csv'):
        lat, lon, radius = search_circle(['nz'], 300)
        save(near_stations(comcat_circle(lat, lon, radius, 5, 1994), ['nz'], 300), 'nz_usgs_m5')

    for region, (m_min, first_year) in {'guerrero': (4, 1994), 'oaxaca': (4, 1994), 'nicoya': (3, 2000)}.items():
        if not have(f'{region}.csv'):
            lat, lon, radius = search_circle([region], 250 if region == 'nicoya' else 300)
            save(near_stations(comcat_circle(lat, lon, radius, m_min, first_year), [region], 300), region)

    if not have('cascadia.csv'):
        save(comcat_circle(48.5, -123.6, 200, 1, 2000), 'cascadia')

    if not have('cook_inlet.csv'):
        box = 'minlatitude=59&maxlatitude=63.6&minlongitude=-154.3&maxlongitude=-145&minmagnitude=2'
        save(comcat(box, 2000), 'cook_inlet')

    if not have('ecuador.csv'):
        parts = [fdsn_text(fetch(f'{ISC}&starttime={y}-01-01&endtime={y + 1}-01-01')) for y in range(1996, END_YEAR - 1)]
        save(pd.concat(parts), 'ecuador')

    if not all(have(f'{r}.csv') for r in JMA_BOXES):
        found = {r: [] for r in JMA_BOXES}
        for year in range(1997, END_YEAR - 1):
            archive = zipfile.ZipFile(io.BytesIO(fetch(f'{JMA}/h{year}.zip')))
            records = []
            for line in ''.join(archive.read(n).decode('latin-1') for n in archive.namelist()).splitlines():
                if len(line) >= 61 and line[0] == 'J':
                    try:
                        records.append(jma_line(line))
                    except ValueError:
                        pass
            df = pd.DataFrame(records, columns=COLUMNS + ['sub'])
            for region, (lat0, lat1, lon0, lon1) in JMA_BOXES.items():
                found[region].append(df[df.latitude.between(lat0, lat1) & df.longitude.between(lon0, lon1)])
            print('JMA', year, flush=True)
        for region, parts in found.items():
            save(pd.concat(parts), region)

    if not have('cascadia_tremor.csv'):
        parts = [pd.read_csv(io.BytesIO(fetch(f'{PNSN}&starttime={y}-01-01T00:00:00&endtime={y + 1}-01-01T00:00:00')),
                             skipinitialspace=True)
                 for y in range(2009, END_YEAR)]
        tremor = pd.concat(parts)
        tremor.columns = [c.strip() for c in tremor.columns]
        start = pd.to_datetime(tremor.starttime.str.strip())
        tremor['t_dec'] = start.map(lambda d: d.year + (d.dayofyear - 1 + d.hour / 24) / (366 if d.is_leap_year else 365))
        tremor = tremor.rename(columns={'lat': 'latitude', 'lon': 'longitude'})
        tremor[['t_dec', 'latitude', 'longitude', 'depth']].to_csv(f'{CATALOGS}/cascadia_tremor.csv', index=False)

    if not have('slab2_ker.npz'):
        from netCDF4 import Dataset
        with open(f'{CATALOGS}/ker_slab2_depth.grd', 'wb') as f:
            f.write(fetch(SLAB2))
        grid = Dataset(f'{CATALOGS}/ker_slab2_depth.grd')
        np.savez(f'{CATALOGS}/slab2_ker.npz', x=grid['x'][:].data, y=grid['y'][:].data, z=grid['z'][:].filled(np.nan))

    if not have('pb2002/steps.dat'):
        os.makedirs(f'{CATALOGS}/pb2002', exist_ok=True)
        with open(f'{CATALOGS}/pb2002/steps.dat', 'wb') as f:
            f.write(fetch(PB2002))


if __name__ == '__main__':
    main()
