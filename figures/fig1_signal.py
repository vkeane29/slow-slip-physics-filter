"""Fig. 1a inset: synthetic GNSS displacement (gray points) and the two-mode model (red and black segments),
the same series whose phase space is Fig. 1b, without and with axes.

    python -m figures.fig1_signal   -> figures/output/fig1a_signal[_axes].pdf, .svg, .png
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from figures.style import BLACK, RED

d = np.load('figures/output/fig1_data.npz')
t, u, gnss, mode = d['t'], d['u'], d['gnss'], d['mode']
keep = t <= 12
t, u, gnss, mode = t[keep], u[keep], gnss[keep][::3], mode[keep]

fig, ax = plt.subplots(figsize=(3.4, 1.6))
ax.plot(t[::3], gnss, 'o', ms=1.4, mfc='none', mec='0.6', mew=0.3)
red = mode == 0
ax.plot(t, np.where(red | np.roll(red, 1), u, np.nan), color=RED, lw=1.4)
ax.plot(t, np.where(~red | np.roll(~red, 1), u, np.nan), color=BLACK, lw=1.4)
ax.set_xlim(t[0], t[-1])
ax.axis('off')
fig.tight_layout(pad=0.1)
for ext in ('pdf', 'svg'):
    fig.savefig(f'figures/output/fig1a_signal.{ext}', transparent=True)
fig.savefig('figures/output/fig1a_signal.png', dpi=250, transparent=True)

ax.axis('on')
ax.set_xlabel('Time (yr)', fontsize=7)
ax.set_ylabel('Displacement (mm)', fontsize=7)
ax.tick_params(labelsize=6.5)
ax.spines[['top', 'right']].set_visible(False)
fig.set_size_inches(3.6, 1.9)
fig.tight_layout(pad=0.3)
for ext in ('pdf', 'svg'):
    fig.savefig(f'figures/output/fig1a_signal_axes.{ext}', transparent=True)
fig.savefig('figures/output/fig1a_signal_axes.png', dpi=250, transparent=True)
print('saved figures/output/fig1a_signal.pdf')
