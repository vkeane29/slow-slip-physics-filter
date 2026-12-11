"""Fig. 4: best-fitting series of each of the nine other margins. Left, displacement (points) and the two-mode fit
(red), with the transitions as dotted lines. Right, the phase space of the fit colored by time (viridis, purple to
yellow), viewed along PC1 as in Fig. 3.

    python -m figures.fig4_plot   -> figures/output/fig4_fits.pdf, .svg, .png
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from figures.style import phase_space

FIT_RED = '#ff1a1a'
d = np.load('figures/output/fig4_data.npz')
n = int(d['n'])

TOP, BOTTOM = 0.985, 0.035
fig = plt.figure(figsize=(7.4, 1.6 * n))
row_h = (TOP - BOTTOM) / n
for i in range(n):
    bottom = TOP - (i + 1) * row_h
    ax = fig.add_axes([0.08, bottom + 0.2 * row_h, 0.54, 0.68 * row_h])
    t, u, model, onsets, seg = d[f'{i}_t'], d[f'{i}_u'], d[f'{i}_model'], d[f'{i}_onsets'], d[f'{i}_segment_t']
    ax.plot(t, u, 'o', ms=1.2, mfc='none', mec='0.6', mew=0.25)
    gap = np.where(np.diff(t) > 30 / 365.25)[0] + 1
    ax.fill_between(np.insert(t, gap, np.nan), np.insert(d[f'{i}_lo'], gap, np.nan), np.insert(d[f'{i}_hi'], gap, np.nan),
                    color=FIT_RED, alpha=0.25, lw=0)
    ax.plot(np.insert(t, gap, np.nan), np.insert(model, gap, np.nan), color=FIT_RED, lw=1.2)
    for k in onsets:
        ax.axvline(k, color='k', lw=0.6, ls=(0, (1, 1.5)))
    ax.set_xlim(t[0], t[-1])
    ax.set_ylabel('mm', fontsize=7)
    ax.tick_params(labelsize=6.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.text(0.005, 1.0, f"{d[f'{i}_name']}, {str(d[f'{i}_key']).split('@')[0][:4]}"
            + (f" ({str(d[f'{i}_key']).split('@')[1]}-earthquake)" if '@' in str(d[f'{i}_key']) else '')
            + f",  $R^2$ = {float(d[f'{i}_r2']):.2f}", transform=ax.transAxes, fontsize=7.5, va='bottom')
    if i == n - 1:
        ax.set_xlabel('Time (yr)', fontsize=7.5)

    ax3 = fig.add_axes([0.58, bottom - 0.12 * row_h, 0.46, 1.26 * row_h], projection='3d')
    pcs = d[f'{i}_pcs']
    colors = plt.cm.viridis(np.linspace(0, 1, len(pcs) - 1))
    phase_space(ax3, [(pcs, colors)], lw=0.9, labels=False, view=(14, -14), flip=True)
    ax3.tick_params(labelsize=5, pad=-3)
    ax3.set_box_aspect(None, zoom=1.0)
    ax3.set_facecolor('none')
    ax3.xaxis.set_major_formatter(plt.NullFormatter())
    ax3.set_ylabel('PC3', fontsize=6, labelpad=-8)
    ax3.set_zlabel('PC2', fontsize=6, labelpad=-8)

for ext in ('pdf', 'svg'):
    fig.savefig(f'figures/output/fig4_fits.{ext}')
fig.savefig('figures/output/fig4_fits.png', dpi=200)
print('saved figures/output/fig4_fits.pdf')
