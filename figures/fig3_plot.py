"""Fig. 3 panels without titles, letters or legend, for labelling by hand: GISB time series with the Savitzky-Golay
filter and the mean physics filter,
mean phi below, and the GNSS-picked transitions as lines through both,
and the phase spaces of the raw data, the Savitzky-Golay filter and the physics filter (red where the delay window
spans at least 17.5 mm, black otherwise), darker with time and viewed along PC1.

    python -m figures.fig3_plot   -> figures/output/fig3_<panel>.pdf, .svg and fig3_all.png
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import MultipleLocator

from figures.style import gradient, phase_space

ROYAL_BLUE, BRIGHT_RED, BLACK = '#2541b2', '#ff1a1a', '#111111'
TRANSITION = '#111111'
VIEW = (10, -5)
d = np.load('figures/output/fig3_data.npz')


def time_series(ax, ax_phi):
    t = d['t']
    ax.plot(t, d['u'], 'o', ms=1.6, mfc='none', mec='0.6', mew=0.3)
    ax.plot(d['day'], d['series_savgol'], color=ROYAL_BLUE, lw=0.8, alpha=0.85)
    ax.plot(t, d['model'], color=BRIGHT_RED, lw=1.4)
    ax.set_ylim(np.nanmin(d['u']) - 2, np.nanmax(d['u']) + 2)
    ax.set_ylabel('Displacement (mm)')
    ax.grid(color='0.92', lw=0.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelbottom=False)

    ax_phi.plot(d['day'], d['phi_day'], color=BLACK, lw=1.2)
    ax_phi.set_ylim(0, 1)
    ax_phi.set_yticks([0, 0.5, 1])
    ax_phi.set_ylabel('Mode weight φ')
    ax_phi.set_xlabel('Time (yr)')
    ax_phi.set_xlim(t[0], t[-1])
    ax_phi.xaxis.set_major_locator(MultipleLocator(1))
    ax_phi.tick_params(axis='x', labelsize=6.5, labelrotation=90)
    ax_phi.grid(color='0.92', lw=0.5)
    ax_phi.spines[['top', 'right']].set_visible(False)
    for k in d['onsets']:
        line = ConnectionPatch(xyA=(k, ax.get_ylim()[1]), coordsA='data', axesA=ax,
                               xyB=(k, 0), coordsB='data', axesB=ax_phi, color=TRANSITION, lw=0.8, ls=(0, (1, 1.5)))
        ax_phi.add_artist(line)


def phase(ax, name, big):
    pcs = d[f'pcs_{name}']
    if name == 'physics':
        n = len(pcs) - 1
        shade = 0.45 + 0.55 * np.arange(n) / n
        colors = np.where(d['red_mode'][:n, None], plt.cm.Reds(shade), plt.cm.Greys(shade))
    else:
        colors = gradient('Reds', len(pcs) - 1)
    phase_space(ax, [(pcs, colors)], lw=1.4 if big else 0.6, labels=big, view=VIEW, flip=True)


def series_figure(size):
    fig = plt.figure(figsize=size)
    ax = fig.add_axes([0.08, 0.36, 0.9, 0.6])
    ax_phi = fig.add_axes([0.08, 0.1, 0.9, 0.22], sharex=ax)
    time_series(ax, ax_phi)
    return fig


panels = {'timeseries': lambda: series_figure((7.4, 2.8)),
          'raw': lambda: _phase_fig('raw', (2.6, 2.6), [0, 0, 1, 1], False),
          'savgol': lambda: _phase_fig('savgol', (2.6, 2.6), [0, 0, 1, 1], False),
          'physics': lambda: _phase_fig('physics', (4.6, 4.4), [-0.03, 0, 0.95, 1], True)}


def _phase_fig(name, size, rect, big):
    fig = plt.figure(figsize=size)
    phase(fig.add_axes(rect, projection='3d'), name, big)
    return fig


for name, make in panels.items():
    fig = make()
    for ext in ('pdf', 'svg'):
        fig.savefig(f'figures/output/fig3_{name}.{ext}')
    plt.close(fig)

fig = plt.figure(figsize=(7.4, 7.0))
ax = fig.add_axes([0.08, 0.80, 0.9, 0.18])
ax_phi = fig.add_axes([0.08, 0.68, 0.9, 0.09], sharex=ax)
time_series(ax, ax_phi)
phase(fig.add_axes([0.0, 0.29, 0.36, 0.29], projection='3d'), 'raw', False)
phase(fig.add_axes([0.0, 0.0, 0.36, 0.29], projection='3d'), 'savgol', False)
phase(fig.add_axes([0.36, 0.0, 0.64, 0.58], projection='3d'), 'physics', True)
fig.savefig('figures/output/fig3_all.png', dpi=200)
print('saved figures/output/fig3_*')
