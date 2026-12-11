"""Fig. 1b: the two-mode model in phase space, colored red where phi < 0.5 and black where phi >= 0.5,
lighter to darker with time. Placed next to the subduction schematic (Fig. 1a).

    python -m figures.fig1_plot   -> figures/output/fig1b_modes.pdf, .svg, .png
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from figures.style import BLACK, RED, phase_space

d = np.load('figures/output/fig1_data.npz')
pcs, phi, t = d['pcs'], d['pc_phi'][:-1], d['pc_t'][:-1]
shade = 0.35 + 0.65 * (t - t.min()) / np.ptp(t)
colors = np.where((phi < 0.5)[:, None], plt.cm.Reds(shade), plt.cm.Greys(shade))

fig = plt.figure(figsize=(3.6, 3.4))
ax = fig.add_axes([-0.04, 0, 0.94, 1], projection='3d')
phase_space(ax, [(pcs, colors)], lw=1.3, view=(12, -8))
ax.legend(handles=[Line2D([], [], color=RED, lw=1.6, label='Red mode (lower $Gr$)'),
                   Line2D([], [], color=BLACK, lw=1.6, label='Black mode (higher $Gr$)')],
          loc='upper right', frameon=False, fontsize=7, bbox_to_anchor=(1.0, 0.97))
for ext in ('pdf', 'svg'):
    fig.savefig(f'figures/output/fig1b_modes.{ext}')
fig.savefig('figures/output/fig1b_modes.png', dpi=220)
print('saved figures/output/fig1b_modes.pdf')
