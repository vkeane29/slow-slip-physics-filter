"""Limit cycles of the thermo-poro-mechanical shear zone against Gr at Le = 5 and 7 (Table S1).

Chebyshev collocation (17 points) on the half-width, with T = Tb and p = 0 at the boundary and zero
gradient at the center, and Radau time stepping.

    python -m paper_tests.filter.gr_sweep            -> results/paper/gr_sweep.csv, results/paper/gr_runs/epsdot_Gr<Gr>_Le<Le>.mat
    python -m paper_tests.filter.gr_sweep validate   -> reruns the red and black modes and compares them with physics_filter/modes/
"""
import os
import sys

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

from physics_filter.series import MODES
from paper_tests.tools import OUT

N = 16
T_END = 40.0
PARAMS = {'n': 3.0, 'alpha': 0.5, 'Ar': 40.0, 'delta': 1e-3, 'mu': 1e-3, 'phi0': 0.01, 'Tb': -100.0}
GR_VALUES = np.round(np.geomspace(6e-7, 6e-6, 11), 9)
LE_VALUES = [5.0, 7.0]
REFERENCE = {'red': 'epsdot_Gr1.1e-06_GISB_big.mat', 'black': 'epsdot_Gr2.5e-06_GISB_small.mat'}


def chebyshev_matrix(n):
    x = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.hstack([2.0, np.ones(n - 1), 2.0]) * (-1.0) ** np.arange(n + 1)
    X = np.tile(x, (n + 1, 1)).T
    D = np.outer(c, 1.0 / c) / (X - X.T + np.eye(n + 1))
    return D - np.diag(D.sum(1))


D1 = 2.0 * chebyshev_matrix(N)
D2 = D1 @ D1


def full_field(interior, boundary):
    """Field on all nodes: fixed value at the boundary, zero gradient at the center."""
    f = np.empty(N + 1)
    f[0] = boundary
    f[1:N] = interior
    f[N] = -(D1[N, :N] @ f[:N]) / D1[N, N]
    return f


def strain_rate(T, p):
    return np.clip(1.0 - p, 0.0, None) ** PARAMS['n'] * np.exp(-(1.0 - PARAMS['alpha']) * PARAMS['Ar'] / (1.0 + PARAMS['delta'] * T))


def rhs(_, y, Gr, Le):
    T = full_field(y[:N - 1], PARAMS['Tb'])
    p = full_field(y[N - 1:], 0.0)
    theta = PARAMS['delta'] * T
    arrhenius = np.exp(PARAMS['Ar'] * theta / (1.0 + theta))
    heating = Gr * np.clip(1.0 - p, 0.0, None) ** PARAMS['n'] * np.exp(PARAMS['alpha'] * PARAMS['Ar'] / (1.0 + theta))
    dT = D2 @ T + (heating - (1.0 - PARAMS['phi0'])) * arrhenius
    dp = (D2 @ p) / Le + (1.0 - PARAMS['phi0']) * PARAMS['mu'] * arrhenius
    return np.concatenate([dT[1:N], dp[1:N]])


def solve(Gr, Le):
    y0 = np.concatenate([np.full(N - 1, PARAMS['Tb']), np.zeros(N - 1)])
    sol = solve_ivp(rhs, (0.0, T_END), y0, method='Radau', args=(Gr, Le), rtol=1e-6, atol=1e-8)
    T = np.array([full_field(y[:N - 1], PARAMS['Tb']) for y in sol.y.T])
    p = np.array([full_field(y[N - 1:], 0.0) for y in sol.y.T])
    return {'times': sol.t.reshape(-1, 1), 'Ts': T, 'Ps': p, 'eps_dot': strain_rate(T, p), 'Gr': Gr, 'Le': Le, **PARAMS}


def displacement(run):
    """Same integration as physics_model.two_mode.load_mode, returning (years, mm)."""
    eps, times = run['eps_dot'], np.asarray(run['times']).flatten()
    diffusivity, half_width, gamma0 = 0.9e-6, 3.15, 3.3e5
    gamma_dot0 = diffusivity * gamma0 / half_width ** 2
    x = np.cos(np.arange(eps.shape[1]) * np.pi / (eps.shape[1] - 1))
    velocity = np.ones_like(eps) * (2 * half_width * gamma_dot0)
    for i in range(1, eps.shape[1]):
        rate = np.maximum(0, eps[:, i - 1]) + np.maximum(0, eps[:, i])
        velocity[:, i] = velocity[:, i - 1] + 2 * half_width * gamma_dot0 * rate * (x[i - 1] - x[i]) / 2
    velocity = velocity - velocity[:, -1:]
    dt = np.diff(times, prepend=times[0])
    disp = np.zeros_like(velocity)
    for k in range(1, len(times)):
        disp[k] = disp[k - 1] + (half_width ** 2 / diffusivity) * ((velocity[k - 1] + velocity[k]) * dt[k] / 2)
    return (half_width ** 2 / diffusivity * times) / 3.15569e7, disp[:, 0] * 2000.0


def cycle(run):
    """Period and displacement step of the limit cycle (NaN when the interface creeps steadily)."""
    years, disp = displacement(run)
    t = np.arange(0.0, years[-1], 1 / 365.25)
    u = np.interp(t, years, disp)
    center_T = np.asarray(run['Ts'])[:, -1]
    out = dict(Gr=float(np.ravel(run['Gr'])[0]), Le=float(np.ravel(run['Le'])[0]), period_yr=np.nan, step_mm=np.nan)

    late = t > 0.25 * t[-1]
    t, u = t[late], u[late]
    detrended = u - np.polyval(np.polyfit(t, u, 1), t)
    rate = -np.gradient(detrended, t)
    if np.ptp(rate) <= 0:
        return out
    peaks, _ = find_peaks(rate, prominence=0.3 * np.ptp(rate), distance=60)
    if len(peaks) < 3 or np.ptp(center_T[len(center_T) // 2:]) < 5.0:
        return out

    centers = t[peaks]

    def columns(width):
        return [np.ones_like(t), t] + [-0.5 * (1.0 + np.tanh((t - c) / width)) for c in centers]

    def coefficients(width):
        return np.linalg.lstsq(np.column_stack(columns(width)), detrended, rcond=None)[0]

    def error(width):
        return np.mean((np.column_stack(columns(width)) @ coefficients(width) - detrended) ** 2)

    grid = np.geomspace(0.5, 40, 25) / 365.25
    w0 = grid[np.argmin([error(w) for w in grid])]
    width = minimize_scalar(error, bounds=(w0 / 1.3, w0 * 1.3), method='bounded').x
    out.update(period_yr=float(np.median(np.diff(centers))), step_mm=float(np.median(coefficients(width)[2:])))
    return out


if __name__ == '__main__':
    if sys.argv[1:] == ['validate']:
        for name, filename in REFERENCE.items():
            stored = sio.loadmat(f'{MODES}/{filename}')
            Gr, Le = float(stored['Gr'].ravel()[0]), float(stored['Le'].ravel()[0])
            print(name, 'stored', cycle(stored), 'rebuilt', cycle(solve(Gr, Le)), flush=True)
        sys.exit()

    os.makedirs(f'{OUT}/gr_runs', exist_ok=True)
    rows = []
    for Le in LE_VALUES:
        for Gr in GR_VALUES:
            run = solve(float(Gr), Le)
            sio.savemat(f'{OUT}/gr_runs/epsdot_Gr{Gr:.3g}_Le{Le:g}.mat', run)
            rows.append(cycle(run))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f'{OUT}/gr_sweep.csv', index=False)
