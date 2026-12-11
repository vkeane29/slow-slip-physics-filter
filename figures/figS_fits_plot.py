"""Figs. S2-S12: two-mode fit at every station of each margin (Cascadia: single mode). Displacement (points), mean fit
(red) with the range of the 15 runs, and the GNSS-picked transitions (dotted).

    python -m figures.figS_fits_plot   -> figures/output/figS_fits_<region>.pdf, .png
"""
import glob

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

FIT_RED = '#ff1a1a'

for path in sorted(glob.glob('figures/output/figS_fits_*.npz')):
    region = path.split('figS_fits_')[1][:-4]
    d = np.load(path, allow_pickle=True)
    n = int(d['n'])
    cols = 2 if n > 8 else 1
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7.4 * cols / (1.35 if cols == 2 else 1), 1.45 * rows + 0.5),
                             squeeze=False)
    for i, ax in enumerate(axes.T.ravel() if cols == 2 else axes.ravel()):
        if i >= n:
            ax.axis('off')
            continue
        t, u, model = d[f'{i}_t'], d[f'{i}_u'], d[f'{i}_model']
        gap = np.where(np.diff(t) > 30 / 365.25)[0] + 1
        T = np.insert(t, gap, np.nan)
        ax.plot(t, u, 'o', ms=1.0, mfc='none', mec='0.6', mew=0.25)
        ax.fill_between(T, np.insert(d[f'{i}_lo'], gap, np.nan), np.insert(d[f'{i}_hi'], gap, np.nan),
                        color=FIT_RED, alpha=0.25, lw=0)
        ax.plot(T, np.insert(model, gap, np.nan), color=FIT_RED, lw=1.0)
        for k in d[f'{i}_onsets']:
            ax.axvline(k, color='k', lw=0.5, ls=(0, (1, 1.5)))
        key = str(d[f'{i}_key'])
        label = key.split('@')[0][:4] + (f" ({key.split('@')[1]}-earthquake)" if '@' in key else '')
        ax.text(0.005, 1.0, f"{label},  $R^2$ = {float(d[f'{i}_r2']):.2f}", transform=ax.transAxes, fontsize=7.5,
                va='bottom')
        ax.set_xlim(t[0], t[-1])
        ax.set_ylabel('mm', fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.spines[['top', 'right']].set_visible(False)
    fig.text(0.5, 0.005, 'Time (yr)', ha='center', fontsize=8)
    fig.tight_layout(rect=(0, 0.015, 1, 1), h_pad=1.2)
    for ext in ('pdf', 'png'):
        fig.savefig(f'figures/output/figS_fits_{region}.{ext}', dpi=200)
    plt.close(fig)
    print(region, n)
