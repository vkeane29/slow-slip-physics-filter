"""Forecast figures in the style of the original paper. Rows: stations. Columns: raw data, Savitzky-Golay filter,
physics filter and the phase space of the physics filter. Each filter is drawn up to the first forecast start and
faded after it, and the one-year forecasts issued every 10 days are colored by the days before the transition.

    python -m figures.fig6_plot [nz|other]   -> figures/output/fig6_forecasts_<set>.pdf, .png
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from figures.style import phase_space

NAME = {'nz_south': 'Kapiti/Manawatu', 'bungo': 'Bungo Channel', 'cook_inlet': 'Cook Inlet', 'nicoya': 'Nicoya', 'boso': 'Boso', 'yaeyama': 'Yaeyama',
        'guerrero': 'Guerrero', 'oaxaca': 'Oaxaca', 'nz': 'Hikurangi'}
COLOR = {'raw': '0.35', 'savgol': '#2541b2', 'physics': '#ff1a1a'}
TITLE = {'raw': 'Raw data', 'savgol': 'Savitzky-Golay filter', 'physics': 'Physics filter'}
CMAP, NORM = plt.cm.inferno_r, Normalize(0, 100)
BEFORE_YEARS = 3.0

which = sys.argv[1] if len(sys.argv) > 1 else 'nz'
d = np.load(f'figures/output/fig6_data_{which}.npz', allow_pickle=True)
n = int(d['n'])
fig = plt.figure(figsize=(12, 2.6 * n + 0.6))
row_h = (0.94 - 0.05) / n
for i in range(n):
    bottom = 0.94 - (i + 1) * row_h
    day, U, T = d[f'{i}_day'], d[f'{i}_U'].copy(), float(d[f'{i}_T'])
    obs = d[f'{i}_observed']
    nearest = np.abs(obs[np.clip(np.searchsorted(obs, day), 0, len(obs) - 1)] - day)
    U[nearest > 3 / 365.25] = np.nan
    start0 = d[f'{i}_starts'][0]
    days_before = d[f'{i}_days_before']
    end = max(d[f'{i}_physics_tp'].max(), T + 0.5)
    lo = start0 - BEFORE_YEARS
    view = (day >= lo) & (day <= end)
    past = view & (day <= start0)
    future = view & (day > start0)
    ylim = []
    axes = []
    for j, label in enumerate(['raw', 'savgol', 'physics']):
        ax = fig.add_axes([0.06 + j * 0.215, bottom + 0.16 * row_h, 0.19, 0.74 * row_h])
        axes.append(ax)
        ax.plot(day[past], U[past], 'o', ms=1.6, mfc='none', mec='0.45', mew=0.3)
        ax.plot(day[future], U[future], 'o', ms=1.6, mfc='none', mec='0.82', mew=0.3)
        if label != 'raw':
            h = d[f'{i}_{label}_history']
            hd = day[:len(h)]
            h = np.where(np.isnan(U[:len(h)]), np.nan, h)
            ax.plot(hd[(hd >= lo) & (hd <= start0)], h[(hd >= lo) & (hd <= start0)], color=COLOR[label], lw=1.1)
            ax.plot(hd[hd > start0], h[hd > start0], color=COLOR[label], lw=1.0, alpha=0.25)
        for k in np.argsort(-days_before):
            ax.plot(d[f'{i}_{label}_tp'][k], d[f'{i}_{label}_P'][k], color=CMAP(NORM(days_before[k])), lw=0.8, alpha=0.9)
        ax.axvline(start0, color='orange', ls='--', lw=1)
        ax.axvline(T, color='k', ls=(0, (1, 1.5)), lw=0.8)
        ax.set_xlim(lo, end)
        ax.tick_params(labelsize=7)
        ax.spines[['top', 'right']].set_visible(False)
        ylim.append(np.nanpercentile(U[view], [0.5, 99.5]))
        P = d[f'{i}_{label}_P']
        ylim.append([np.nanmin(P), np.nanmax(P)])
        if i == 0:
            ax.set_title(TITLE[label], fontsize=10, color=COLOR[label])
        if j == 0:
            ax.set_ylabel('mm', fontsize=8)
            key = str(d[f'{i}_key'])
            ax.text(0.02, 0.97, f"{key.split('@')[0][:4]}" + (f" ({key.split('@')[1]})" if '@' in key else ''),
                    transform=ax.transAxes, fontsize=9, va='top', weight='bold',
                    bbox=dict(facecolor='white', edgecolor='none', pad=1))
            if which not in ('nz', 'nz_all'):
                ax.text(0.02, 0.84, NAME[str(d[f'{i}_region'])], transform=ax.transAxes, fontsize=7.5, va='top',
                        bbox=dict(facecolor='white', edgecolor='none', pad=1))
    y0, y1 = np.min([y[0] for y in ylim]), np.max([y[1] for y in ylim])
    pad = 0.05 * (y1 - y0)
    for ax in axes:
        ax.set_ylim(y0 - pad, y1 + pad)

    ax3 = fig.add_axes([0.70, bottom, 0.24, row_h], projection='3d')
    hist = d[f'{i}_pcs_history']
    parts = [(hist, np.tile(matplotlib.colors.to_rgba('0.6', 0.5), (len(hist) - 1, 1)))]
    for k in np.argsort(-days_before):
        f = d[f'{i}_pcs_forecast'][k]
        parts.append((f, np.tile(CMAP(NORM(days_before[k])), (len(f) - 1, 1))))
    phase_space(ax3, parts, lw=0.8, labels=False, view=(14, -14), flip=True)
    ax3.tick_params(labelsize=5, pad=-3)
    ax3.xaxis.set_major_formatter(plt.NullFormatter())
    ax3.set_ylabel('PC3', fontsize=6, labelpad=-8)
    ax3.set_zlabel('PC2', fontsize=6, labelpad=-8)
    ax3.set_facecolor('none')
    if i == 0:
        ax3.set_title('Phase space (physics)', fontsize=10, color=COLOR['physics'])

cax = fig.add_axes([0.955, 0.3, 0.012, 0.4])
cb = fig.colorbar(plt.cm.ScalarMappable(NORM, CMAP), cax=cax)
cb.ax.invert_yaxis()
cb.set_label('Days before transition', fontsize=8)
cb.ax.tick_params(labelsize=7)
fig.text(0.4, 0.01, 'Time (yr)', fontsize=9, ha='center')
for ext in ('pdf', 'png'):
    fig.savefig(f'figures/output/fig6_forecasts_{which}.{ext}', dpi=200)
print('saved', f'figures/output/fig6_forecasts_{which}.pdf')
