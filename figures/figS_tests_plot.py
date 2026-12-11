"""Figs. S1, S13 and S14 from the saved test results.

S1:  median interval between transitions against the threshold fraction f (results/paper/thresholds.csv,
     published recurrence from recurrence.csv).
S13: Cascadia tremor during releases (cascadia_tremor.csv, cascadia_tremor_daily.csv).
S14: shared-parameter control (shared_control.csv).

    python -m figures.figS_tests_plot   -> figures/output/figS1_thresholds, figS13_tremor, figS14_shared (.pdf, .png)
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HELVETICA_NEUE = '/System/Library/Fonts/HelveticaNeue.ttc'
if os.path.exists(HELVETICA_NEUE):
    matplotlib.font_manager.fontManager.addfont(HELVETICA_NEUE)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'],
                     'pdf.fonttype': 42, 'font.size': 8, 'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False})

PAPER = 'results/paper'
SHALLOW, DEEP = '#e07b00', '#2c6fbb'
DEPTH = {'Hikurangi': SHALLOW, 'Boso': SHALLOW, 'Manta': SHALLOW, 'Nicoya': SHALLOW, 'Cascadia': DEEP,
         'Kapiti/Manawatu': DEEP, 'Bungo Channel': DEEP, 'Yaeyama': DEEP, 'Cook Inlet': DEEP, 'Guerrero': DEEP,
         'Oaxaca': DEEP}
ORDER = ['Cascadia', 'Hikurangi', 'Kapiti/Manawatu', 'Boso', 'Bungo Channel', 'Yaeyama', 'Cook Inlet', 'Nicoya',
         'Guerrero', 'Oaxaca', 'Manta']


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(f'figures/output/{name}.{ext}', dpi=250)
    print('saved', f'figures/output/{name}.pdf')


def thresholds():
    t = pd.read_csv(f'{PAPER}/thresholds.csv').set_index('margin')
    published = pd.read_csv(f'{PAPER}/recurrence.csv').set_index('margin')
    fractions = [c for c in t.columns if c != 'plateau']
    f = np.array(fractions, float)
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.4), sharex=True)
    for ax, margin in zip(axes.flat, ORDER):
        y = t.loc[margin, fractions].values.astype(float)
        if margin in published.index:
            lo, hi = published.loc[margin, ['published_lo', 'published_hi']]
            ax.axhspan(lo * 0.9, hi * 1.1, color='0.88', lw=0, zorder=0)
        ax.plot(f, y, '-o', color=DEPTH[margin], ms=3, lw=1)
        plateau = t.loc[margin, 'plateau']
        if np.isfinite(plateau):
            k = int(np.argmin(np.abs(f - plateau)))
            ax.plot(f[k], y[k], 'o', ms=8, mfc='none', mec='k', mew=1)
            ax.text(0.97, 0.06, f'f = {plateau:.2f}', transform=ax.transAxes, ha='right', fontsize=7)
        else:
            ax.text(0.97, 0.06, 'no plateau', transform=ax.transAxes, ha='right', fontsize=7, color='0.4')
        ax.set_title(margin, fontsize=8.5)
        ax.set_ylim(0, np.nanmax(y) * 1.15)
    axes.flat[-1].axis('off')
    for ax in axes[-1]:
        ax.set_xlabel('Threshold fraction f')
    axes[-2, -1].tick_params(labelbottom=True)
    axes[-2, -1].set_xlabel('Threshold fraction f')
    for ax in axes[:, 0]:
        ax.set_ylabel('Median interval (yr)')
    legend = axes.flat[-1]
    legend.plot([], [], '-o', color='0.3', ms=3, label='median interval')
    legend.plot([], [], 'o', ms=8, mfc='none', mec='k', label='plateau used')
    legend.fill_between([], [], color='0.88', label='published recurrence')
    legend.legend(loc='center', frameon=False, fontsize=7.5)
    fig.tight_layout()
    save(fig, 'figS1_thresholds')


def tremor():
    r = pd.read_csv(f'{PAPER}/cascadia_tremor.csv')
    daily = pd.read_csv(f'{PAPER}/cascadia_tremor_daily.csv')
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.2, 4.6), gridspec_kw=dict(height_ratios=[1, 1.1], hspace=0.45))
    x = np.arange(len(r))
    a.bar(x, r.ratio, color=DEEP, width=0.6)
    a.axhline(1, color='0.3', lw=0.7, ls=(0, (4, 3)))
    for k, row in r.iterrows():
        a.text(k, row.ratio + 0.08, f'p = {row.p:.3f}' if row.p >= 0.001 else 'p < 0.001', ha='center', fontsize=6.5)
    a.set_xticks(x, r.station)
    a.set_ylim(0, r.ratio.max() * 1.2)
    a.set_ylabel('Tremor rate during releases /\nrate between releases')
    a.set_title('(a) Tremor within 100 km of each station', loc='left', fontsize=8.5)
    d = daily[daily.station == 'ALBH']
    weekly = d.assign(week=(d.t * 52.18).astype(int)).groupby('week').agg(t=('t', 'mean'), tremor=('tremor', 'sum'),
                                                                          release=('release', 'max'))
    b.bar(weekly.t, weekly.tremor, width=1 / 52.18, color='0.35', lw=0)
    on = d.release.values.astype(int)
    edges = np.flatnonzero(np.diff(np.r_[0, on, 0]))
    for s, e in zip(edges[::2], edges[1::2]):
        b.axvspan(d.t.values[s], d.t.values[min(e, len(d) - 1)], color=DEEP, alpha=0.25, lw=0)
    b.set_xlim(d.t.min(), d.t.max())
    b.set_ylabel('Tremor per week')
    b.set_xlabel('Time (yr)')
    b.set_title('(b) ALBH: weekly tremor and release windows (shaded)', loc='left', fontsize=8.5)
    save(fig, 'figS13_tremor')


def shared():
    s = pd.read_csv(f'{PAPER}/shared_control.csv')
    per = s.groupby(['margin', 'key']).agg(picked=('r2_picked', 'first'), random=('r2_random', 'median')).reset_index()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.35))
    a.plot([-0.1, 1], [-0.1, 1], color='0.5', lw=0.7, ls=(0, (4, 3)))
    for margin, g in per.groupby('margin'):
        a.plot(g.random, g.picked, 'o' if margin == 'Hikurangi' else 's', ms=5 if margin == 'Hikurangi' else 3.5,
               color=DEPTH[margin], mec='white', mew=0.4, alpha=0.9)
    a.set_xlim(-0.05, 1)
    a.set_ylim(-0.05, 1)
    a.set_aspect('equal')
    a.set_xlabel('$R^2$, random transitions (median of 5)')
    a.set_ylabel('$R^2$, GNSS-picked transitions')
    a.text(0.05, 0.93, 'picked better', fontsize=7, color='0.4')
    a.text(0.62, 0.04, 'random better', fontsize=7, color='0.4')
    a.plot([], [], 'o', color='0.4', ms=5, label='Hikurangi')
    a.plot([], [], 's', color='0.4', ms=3.5, label='other margins')
    a.plot([], [], 's', color=SHALLOW, ms=4, label='shallow')
    a.plot([], [], 's', color=DEEP, ms=4, label='deep')
    a.legend(loc='lower right', bbox_to_anchor=(1.0, 0.1), fontsize=6.5, frameon=False, handletextpad=0.3)
    a.set_title('(a)', loc='left', fontsize=8.5)
    share = s.groupby('margin').agg(better=('picked_better', 'mean'), series=('key', 'nunique')).reindex(ORDER)
    y = np.arange(len(share))
    b.barh(y, share.better * 100, color=[DEPTH[m] for m in share.index], height=0.6)
    b.axvline(50, color='0.3', lw=0.7, ls=(0, (4, 3)))
    for k, (m, row) in enumerate(share.iterrows()):
        b.text(row.better * 100 + 1.5, k, f'{row.better:.0%} ({int(row.series)})', va='center', fontsize=6.5)
    b.set_yticks(y, share.index)
    b.invert_yaxis()
    b.set_xlim(0, 118)
    b.set_xticks([0, 25, 50, 75, 100])
    b.set_xlabel('Comparisons where picked transitions fit better (%)')
    b.set_title('(b)', loc='left', fontsize=8.5)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.92)
    save(fig, 'figS14_shared')


thresholds()
tremor()
shared()
