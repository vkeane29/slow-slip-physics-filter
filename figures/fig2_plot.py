"""Fig. 2 panels without titles, letters or legend, for labelling by hand: ALBH time series and the phase spaces of
the raw data, the Savitzky-Golay filter and the physics filter. In the time series, each curve has its own linear
trend and offset at the 2015.7 antenna change, fitted from 2005, removed for display.

    python -m figures.fig2_plot   -> figures/output/fig2_<panel>.pdf, .svg and fig2_all.png
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from figures.style import gradient, phase_space

LIGHT_BLUE, BRIGHT_RED = '#2541b2', '#ff1a1a'
ANTENNA_CHANGE = 2015.70

START = 2005.0
suffix = ''
d = np.load('figures/output/fig2_data.npz')


def flatten(t, u):
    """Remove a least-squares line plus an offset at the antenna change."""
    A = np.column_stack([np.ones_like(t), t - START, (t >= ANTENNA_CHANGE).astype(float)])
    coef = np.linalg.lstsq(A, u, rcond=None)[0]
    return u - A @ coef


def time_series(ax):
    keep, keep_day = d['t'] >= START, d['day'] >= START
    t, day = d['t'][keep], d['day'][keep_day]
    ax.plot(t, flatten(t, d['u'][keep]), 'o', ms=1.6, mfc='none', mec='0.6', mew=0.3)
    ax.plot(day, flatten(day, d['series_savgol'][keep_day]), color=LIGHT_BLUE, lw=0.8, alpha=0.85)
    physics = flatten(day, d['series_physics_fit'][keep_day])
    for part in (day < ANTENNA_CHANGE, day >= ANTENNA_CHANGE):
        ax.plot(day[part], physics[part], color=BRIGHT_RED, lw=1.4)
    ax.set_xlim(START, d['t'].max())
    ax.set_ylabel('Displacement (mm)')
    ax.set_xlabel('Time (yr)')
    ax.grid(color='0.92', lw=0.5)
    ax.spines[['top', 'right']].set_visible(False)


def phase(ax, name, big):
    pcs = d[f'pcs_{name}']
    phase_space(ax, [(pcs, gradient('Reds', len(pcs) - 1))], lw=1.4 if big else 0.6, labels=big)


panels = {'timeseries': ((7.4, 1.9), lambda f: time_series(f.add_axes([0.08, 0.22, 0.9, 0.74]))),
          'raw': ((2.6, 2.6), lambda f: phase(f.add_axes([0, 0, 1, 1], projection='3d'), 'raw', False)),
          'savgol': ((2.6, 2.6), lambda f: phase(f.add_axes([0, 0, 1, 1], projection='3d'), 'savgol', False)),
          'physics': ((4.6, 4.4), lambda f: phase(f.add_axes([-0.03, 0, 0.95, 1], projection='3d'), 'physics', True))}
for name, (size, draw) in panels.items():
    fig = plt.figure(figsize=size)
    draw(fig)
    for ext in ('pdf', 'svg'):
        fig.savefig(f'figures/output/fig2_{name}{suffix}.{ext}')
    plt.close(fig)

fig = plt.figure(figsize=(7.4, 6.2))
time_series(fig.add_axes([0.08, 0.75, 0.9, 0.22]))
phase(fig.add_axes([0.0, 0.33, 0.36, 0.33], projection='3d'), 'raw', False)
phase(fig.add_axes([0.0, 0.0, 0.36, 0.33], projection='3d'), 'savgol', False)
phase(fig.add_axes([0.36, 0.0, 0.64, 0.68], projection='3d'), 'physics', True)
fig.savefig(f'figures/output/fig2_all{suffix}.png', dpi=200)
print(f'saved figures/output/fig2_*{suffix}')
