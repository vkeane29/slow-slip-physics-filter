"""Pin positions for the world map: the mean station position of each region and its slow slip depth class.

    python -m figures.fig_map_data   -> figures/output/fig_map_regions.csv
"""
import json

import numpy as np
import pandas as pd

NAME = {'nz': 'Hikurangi', 'nz_south': 'Kapiti/Manawatu', 'boso': 'Boso', 'bungo': 'Bungo Channel',
        'yaeyama': 'Yaeyama', 'cook_inlet': 'Cook Inlet', 'cascadia': 'Cascadia', 'guerrero': 'Guerrero',
        'oaxaca': 'Oaxaca', 'nicoya': 'Nicoya', 'ecuador': 'Manta'}

regions = json.load(open('config/regions.json'))
rows = []
for key, r in regions.items():
    lat, lon = np.array([c for s, c in r['coords'].items() if s not in r.get('exclude', [])]).T
    rows.append((key, NAME[key], lat.mean(), lon.mean(), r['depth_class'].split('-')[0], len(lat)))
out = pd.DataFrame(rows, columns=['region', 'label', 'lat', 'lon', 'depth', 'stations'])
out.to_csv('figures/output/fig_map_regions.csv', index=False)
print(out)
