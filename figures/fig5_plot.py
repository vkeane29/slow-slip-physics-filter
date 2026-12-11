"""Fig. 5: rate of brittle earthquakes during releases relative to between releases, against its p-value, one point per
margin: near-station earthquakes (circles), or earthquakes on the mapped slow-slip patch for Boso (square).

    python -m figures.fig5_plot   -> figures/output/fig5_seismicity.pdf, .svg, .png
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figures.style  # noqa: F401

SHALLOW, DEEP = '#e07b00', '#2c6fbb'
LABELS = {
    'Hikurangi, near stations': ('Hikurangi', (8, 0)),
    'Boso, slow slip patch': ('Boso', (-8, 4)),
    'Manta': ('Manta', (8, 0)),
    'Bungo Channel': ('Bungo Channel', (8, -4)),
    'Yaeyama': ('Yaeyama', None),
    'Kapiti/Manawatu': ('Kapiti/Manawatu', None),
    'Cook Inlet': ('Cook Inlet', None),
    'Cascadia': ('Cascadia', None),
}
COLUMN = {'Yaeyama': 0.62, 'Kapiti/Manawatu': 0.44, 'Cook Inlet': 0.26, 'Cascadia': 0.08}

d = pd.read_csv('figures/output/fig5_data_one_per_margin.csv').query("kind == 'brittle'")
fig, ax = plt.subplots(figsize=(5.6, 3.8))
for r in d.itertuples():
    x, y = r.ratio, -np.log10(r.p)
    ax.plot(x, y, 's' if 'patch' in r.label else 'o', ms=8, color=SHALLOW if r.depth == 'shallow' else DEEP, mec='white', zorder=3)
    text, offset = LABELS[r.label]
    if offset is None:
        ax.annotate(text, (x, y), xytext=(1.12, COLUMN[r.label]), textcoords='data', fontsize=7, va='center',
                    arrowprops=dict(arrowstyle='-', color='0.55', lw=0.5, shrinkA=1, shrinkB=4))
    else:
        ax.annotate(text, (x, y), xytext=offset, textcoords='offset points', fontsize=7,
                    ha='right' if offset[0] < 0 else 'left', va='center')

ax.axhline(-np.log10(0.05), color='0.3', lw=0.7, ls=(0, (3, 2)))
ax.axvline(1, color='#7b5ea7', lw=0.9, ls=(0, (5, 3)))
ax.text(0.99, -np.log10(0.05) + 0.06, 'p = 0.05', transform=ax.get_yaxis_transform(), fontsize=7, ha='right', color='0.35')
ax.text(1, 0.94, 'no change in seismicity\naround transitions', transform=ax.get_xaxis_transform(), fontsize=7, color='#7b5ea7',
        ha='center', va='center', linespacing=1.2, bbox=dict(facecolor='white', edgecolor='none', pad=2))
ax.set_yticks([-np.log10(v) for v in (1, 0.1, 0.01, 0.001)])
ax.set_yticklabels(['1', '0.1', '0.01', '0.001'])
ax.set_ylim(-0.1, 2.9)
ax.set_xlim(0.75, 1.95)
ax.set_ylabel('p-value')
ax.set_xlabel('Earthquake rate during releases / rate between releases')
ax.plot([], [], 'o', color=SHALLOW, mec='white', ms=8, label='shallow slow slip')
ax.plot([], [], 'o', color=DEEP, mec='white', ms=8, label='deep slow slip')
ax.plot([], [], 's', color='0.55', mec='white', ms=8, label='on the slow-slip patch')
ax.legend(loc='lower right', frameon=False, fontsize=7.5)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
for ext in ('pdf', 'svg'):
    fig.savefig(f'figures/output/fig5_seismicity.{ext}')
fig.savefig('figures/output/fig5_seismicity.png', dpi=220)
print('saved figures/output/fig5_seismicity.pdf')
