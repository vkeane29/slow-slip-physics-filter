"""Shared figure style: colors and the 3D phase space panel."""
import matplotlib
import numpy as np
from matplotlib.ticker import FuncFormatter, MultipleLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection

RED, BLACK, BLUE, GRAY = '#c0392b', '#222222', '#1f3fbf', '#8c8c8c'
PANE = (0.94, 0.94, 0.94, 0.3)

matplotlib.rcParams.update({'font.size': 8, 'font.family': 'Arial', 'axes.linewidth': 0.6, 'svg.fonttype': 'none',
                            'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42})


def tick_step(span):
    for step in (0.5, 1, 2, 5, 10, 20, 50):
        if span / step <= 4:
            return step
    return 100


def rounded_ticks(lo, hi):
    step = tick_step(hi - lo)
    first, last = np.ceil(lo / step) * step, np.floor(hi / step) * step
    return list(np.arange(first, last + step / 2, step))


def phase_space(ax, parts, lw=1.8, view=(18, -62), labels=True, flip=False):
    """Draw (pcs, colors) parts with PC2 vertical, PC1 across and PC3 into the page."""
    xyz_all = []
    for pcs, colors in parts:
        xyz = np.column_stack([pcs[:, 0], pcs[:, 2], -pcs[:, 1] if flip else pcs[:, 1]])
        points = xyz.reshape(-1, 1, 3)
        segments = np.concatenate([points[:-1], points[1:]], 1)
        ax.add_collection3d(Line3DCollection(segments, colors=colors, linewidths=lw, capstyle='round', joinstyle='round'))
        xyz_all.append(xyz)
    xyz = np.vstack(xyz_all)
    xyz = xyz[np.isfinite(xyz).all(1)]
    for k, (axis, setter, ticks_setter) in enumerate([(ax.xaxis, ax.set_xlim, ax.set_xticks),
                                                        (ax.yaxis, ax.set_ylim, ax.set_yticks),
                                                        (ax.zaxis, ax.set_zlim, ax.set_zticks)]):
        lo, hi = xyz[:, k].min(), xyz[:, k].max()
        pad = 0.05 * (hi - lo)
        ticks = rounded_ticks(lo, hi)
        setter(lo - pad, hi + pad)
        ticks_setter(ticks)
        axis.set_minor_locator(MultipleLocator(tick_step(hi - lo) / 2))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f'{v + 0.0:g}'))
        axis.set_pane_color(PANE)
        axis.line.set_color('gainsboro')
        axis._axinfo['grid'].update(color='gainsboro', linewidth=0.5)
    ax.invert_xaxis()
    ax.tick_params(labelsize=6.5, pad=-1)
    if labels:
        ax.set_xlabel('Principal Component 1', labelpad=-4, fontsize=7)
        ax.set_ylabel('Principal Component 3', labelpad=-4, fontsize=7)
        ax.set_zlabel('Principal Component 2', labelpad=-4, fontsize=7)
    ax.view_init(elev=view[0], azim=view[1])


def gradient(cmap, n, start=0.35, end=1.0):
    return matplotlib.cm.get_cmap(cmap)(np.linspace(start, end, n))
