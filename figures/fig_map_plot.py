"""Fig. 1C: world map (Robinson projection centered on the Pacific) with a pin for each region, colored by slow slip
depth, and the plate boundaries of PB2002 (Bird, 2003). Coastlines are from Natural Earth. Both are downloaded to
data/basemap/ on first use.

    python -m figures.fig_map_plot   -> figures/output/fig_map.pdf, .png
"""
import json
import os
import urllib.request

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from matplotlib.transforms import ScaledTranslation

HELVETICA_NEUE = '/System/Library/Fonts/HelveticaNeue.ttc'
if os.path.exists(HELVETICA_NEUE):
    matplotlib.font_manager.fontManager.addfont(HELVETICA_NEUE)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'],
                     'pdf.fonttype': 42})

SHALLOW, DEEP = '#e07b00', '#2c6fbb'
CENTER = 180
LAT = np.arange(0, 91, 5)
RX = [1.0000, 0.9986, 0.9954, 0.9900, 0.9822, 0.9730, 0.9600, 0.9427, 0.9216, 0.8962, 0.8679, 0.8350, 0.7986, 0.7597,
      0.7186, 0.6732, 0.6213, 0.5722, 0.5322]
RY = [0.0000, 0.0620, 0.1240, 0.1860, 0.2480, 0.3100, 0.3720, 0.4340, 0.4958, 0.5571, 0.6176, 0.6769, 0.7346, 0.7903,
      0.8435, 0.8936, 0.9394, 0.9761, 1.0000]
# label offsets in points from the pin head
OFFSET = {'Hikurangi': (14, 6), 'Kapiti/Manawatu': (-12, -16), 'Boso': (14, 1), 'Bungo Channel': (-22, 14),
          'Yaeyama': (-14, -14), 'Cook Inlet': (-14, 10), 'Cascadia': (14, 6), 'Guerrero': (-24, 10),
          'Oaxaca': (14, 16), 'Nicoya': (16, -2), 'Manta': (16, -6)}

# trench names placed on the ocean side (name, lon, lat, alignment)
TRENCH = [('Hikurangi Trough', 182, -44.5, 'left'), ('Nankai Trough', 134, 27.5, 'left'), ('Sagami Trough', 146, 34.5, 'left'),
          ('Ryukyu Trench', 131, 20.5, 'left'), ('Aleutian Trench', -177, 47.5, 'center'),
          ('Cascadia\nSubduction Zone', -129, 44, 'right'), ('Middle America Trench', -99, 7.5, 'right'),
          ('Colombia–Ecuador Trench', -85, -5, 'right')]
# display-only shift so the two New Zealand pins do not hide each other
NUDGE = {'Kapiti/Manawatu': (-2.0, 0.0)}
HALO = [patheffects.withStroke(linewidth=2.2, foreground='white')]
SUBDUCTION = '#8a3b2e'


def robinson(lon, lat):
    """Robinson x, y for longitudes already measured from the central meridian (degrees, may exceed 180)."""
    lat = np.asarray(lat, float)
    a = np.abs(lat)
    return 0.8487 * np.interp(a, LAT, RX) * np.radians(lon), 1.3523 * np.interp(a, LAT, RY) * np.sign(lat)


def relative(lon):
    return (np.asarray(lon) - CENTER + 180) % 360 - 180


def pin_marker(h=2.4):
    c = np.arccos(1 / h)
    theta = np.linspace(-np.pi / 2 + c, 3 * np.pi / 2 - c, 60)
    xy = np.vstack([[0, 0], np.column_stack([np.cos(theta), h + np.sin(theta)]), [0, 0]])
    return Path(xy, closed=True), h


BASEMAP = {'data/basemap/ne_110m_land.geojson':
           'https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson',
           'data/basemap/PB2002_boundaries.json':
           'https://raw.githubusercontent.com/fraxen/tectonicplates/master/GeoJSON/PB2002_boundaries.json'}
for path, url in BASEMAP.items():
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(url, path)

regions = pd.read_csv('figures/output/fig_map_regions.csv')
land = json.load(open('data/basemap/ne_110m_land.geojson'))

fig, ax = plt.subplots(figsize=(7.2, 4.15))
edge_lat = np.linspace(-90, 90, 181)
ex, ey = robinson(np.full_like(edge_lat, 180), edge_lat)
outline = Path(np.column_stack([np.r_[ex, -ex[::-1]], np.r_[ey, ey[::-1]]]), closed=True)
ax.add_patch(PathPatch(outline, facecolor='#eef3f8', edgecolor='none', zorder=0))

for lon in range(-180, 181, 30):
    x, y = robinson(np.full(91, lon), np.linspace(-90, 90, 91))
    ax.plot(x, y, color='white', lw=0.6, zorder=1)
for lat in range(-60, 61, 30):
    x, y = robinson(np.linspace(-180, 180, 181), np.full(181, lat))
    ax.plot(x, y, color='white', lw=0.6, zorder=1)

for feature in land['features']:
    geom = feature['geometry']
    polygons = geom['coordinates'] if geom['type'] == 'MultiPolygon' else [geom['coordinates']]
    for poly in polygons:
        ring = np.array(poly[0])
        if ring[:, 1].min() < -60:
            continue
        lon = np.degrees(np.unwrap(np.radians(relative(ring[:, 0]))))
        for shift in (-360, 0, 360):
            x, y = robinson(lon + shift, ring[:, 1])
            patch = ax.fill(x, y, color='#d9d9d6', lw=0, zorder=2)[0]
            patch.set_clip_path(outline, ax.transData)

for feature in json.load(open('data/basemap/PB2002_boundaries.json'))['features']:
    line = np.array(feature['geometry']['coordinates'])
    lon = np.degrees(np.unwrap(np.radians(relative(line[:, 0]))))
    sub = feature['properties']['Type'] == 'subduction'
    for shift in (-360, 0, 360):
        x, y = robinson(lon + shift, line[:, 1])
        seg = ax.plot(x, y, color=SUBDUCTION if sub else '0.72', lw=1.0 if sub else 0.4, zorder=3, solid_capstyle='round')[0]
        seg.set_clip_path(outline, ax.transData)

for name, lon, lat, ha in TRENCH:
    x, y = robinson(relative(lon), lat)
    ax.text(x, y, name, fontsize=6, style='italic', color=SUBDUCTION, ha=ha, va='center', zorder=4,
            linespacing=1.1, path_effects=HALO)
ax.add_patch(PathPatch(outline, facecolor='none', edgecolor='0.55', lw=0.6, zorder=3))

marker, h = pin_marker()
PIN = 25
scale = 0.5 * PIN / (h + 1)
radius = scale
head = ax.transData + ScaledTranslation(0, h * scale / 72, fig.dpi_scale_trans)
for r in regions.sort_values('depth').itertuples():
    dlon, dlat = NUDGE.get(r.label, (0, 0))
    x, y = robinson(relative(r.lon + dlon), r.lat + dlat)
    color = SHALLOW if r.depth == 'shallow' else DEEP
    ax.plot(x, y, marker=marker, ms=PIN, color=color, mec='white', mew=0.6, zorder=5)
    dx, dy = OFFSET[r.label]
    ax.annotate(r.label, (x, y), xycoords=head, xytext=(dx * 1.6, dy * 1.6), textcoords='offset points', fontsize=9, weight='medium', zorder=6, path_effects=HALO,
                ha='left' if OFFSET[r.label][0] > 0 else 'right', va='center',
                arrowprops=dict(arrowstyle='-', color='0.2', lw=0.6, shrinkA=1, shrinkB=radius))

centered = Path(marker.vertices - [0, (h + 1) / 2], closed=True)
ax.plot([], [], marker=centered, ms=11, color=SHALLOW, ls='none', label='shallow slow slip')
ax.plot([], [], marker=centered, ms=11, color=DEEP, ls='none', label='deep slow slip')
ax.plot([], [], color=SUBDUCTION, lw=1.2, label='subduction zone')
ax.plot([], [], color='0.72', lw=0.7, label='other plate boundary')
fig.legend(loc='lower center', frameon=True, fancybox=False, edgecolor='0.3', framealpha=1, fontsize=7.5,
           ncol=4, handlelength=1.6, handleheight=2.2, handletextpad=0.5, columnspacing=1.8, borderpad=0.5)
ax.set_aspect('equal')
ax.set_xlim(-0.8487 * np.pi * 1.01, 0.8487 * np.pi * 1.01)
ax.set_ylim(-1.3523 * 1.02, 1.3523 * 1.02)
ax.axis('off')
fig.tight_layout(pad=0.2, rect=(0, 0.065, 1, 1))
for ext in ('pdf', 'png'):
    fig.savefig(f'figures/output/fig_map.{ext}', dpi=250)
print('saved figures/output/fig_map.pdf')
