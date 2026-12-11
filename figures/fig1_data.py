"""Data for Fig. 1b: the two-mode model in phase space.

Segments alternate between the red mode (phi = 0) and the black mode (phi = 1), with lengths equal to the
intervals between the GISB transitions, so the interface stays in each mode for one or more cycles. Delay
vectors that span a switch between modes mix the two and are left out of the drawing. Synthetic GNSS points add
Gaussian noise (2 mm) to the model, for the displacement sketch in panel (a).

    python -m figures.fig1_data [lag_days, default 100 as at GISB]   -> figures/output/fig1_data.npz
"""
import sys

import numpy as np
from sklearn.decomposition import PCA

from physics_filter.model import simulate
from physics_filter.series import DAYS, RESULTS, modes



def forward_embed(x, lag, dim=3):
    n = len(x) - (dim - 1) * lag
    return np.column_stack([x[i * lag:i * lag + n] for i in range(dim)])


LAG = 100
NOISE_MM = 2.0

red, black = modes()
onsets = np.load(f'{RESULTS}/fits/nz/GISB.npz')['onsets']
bounds = np.r_[0.0, np.cumsum(np.diff(onsets))]
t = np.arange(0, bounds[-1], 1 / DAYS)
u, phi, mode = np.zeros_like(t), np.zeros_like(t), np.zeros_like(t)
level = 0.0
for k, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
    m = (t >= a) & (t < b)
    phi_value = float(k % 2)
    seg, seg_phi = simulate(t[m], red, black, [1e6, 3.0, 3.0, 0.0, 0.0, 0.0, phi_value])
    u[m] = seg - seg[0] + level
    phi[m] = seg_phi
    mode[m] = phi_value
    level = u[m][-1]
u = u - np.polyval(np.polyfit(t, u, 1), t)

lag = int(sys.argv[1]) if len(sys.argv) > 1 else LAG
pcs = PCA(3).fit_transform(forward_embed(u, lag))
window_mode = forward_embed(mode, lag)
one_mode = window_mode.min(1) == window_mode.max(1)
pcs_drawn = np.where(one_mode[:, None], pcs, np.nan)
noise = np.random.default_rng(3).normal(0, NOISE_MM, len(t))
np.savez('figures/output/fig1_data.npz', t=t, u=u, phi=phi, mode=mode, lag=lag, pcs=pcs_drawn, pc_phi=mode[:len(pcs)],
         pc_t=t[:len(pcs)], gnss=u + noise)
print('lag', lag, 'saved figures/output/fig1_data.npz')
