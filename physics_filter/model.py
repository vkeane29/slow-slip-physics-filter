"""Two-mode thermo-poro-mechanical model.

The red and black modes are displacement time series integrated from the strain rates
of the PDE solutions in physics_filter/modes/. Within a segment the modal weight phi relaxes
from phi_init toward 1 (red mode -> black mode) with time constant tau.
"""
import numpy as np
import scipy.io as sio
from scipy.interpolate import interp1d

PARAMS = ['tau', 'shift_red', 'shift_black', 'offset_red', 'offset_black', 'slope', 'phi_init']
BOUNDS = [(0.1, 3.0),
          (-5.0, 5.0),
          (-5.0, 5.0),
          (-8.0, 8.0),
          (-8.0, 8.0),
          (0.0, 30.0),
          (0.0, 0.25)]

DIFFUSIVITY = 0.9e-6
HALF_WIDTH = 3.15
GAMMA0 = 3.3e5
SECONDS_PER_YEAR = 3.15569e7
SCALE_MM = 2000.0


def load_mode(path):
    """Displacement (mm) against time (yr) for one strain-rate file, as an interpolating function."""
    data = sio.loadmat(path)
    eps_dot = data['eps_dot']
    times = data['times'].flatten()

    gamma_dot0 = DIFFUSIVITY * GAMMA0 / HALF_WIDTH ** 2
    n = eps_dot.shape[1]
    x = np.cos(np.arange(n) * np.pi / (n - 1))

    velocity = np.ones_like(eps_dot) * (2 * HALF_WIDTH * gamma_dot0)
    for i in range(1, n):
        rate = np.maximum(0, eps_dot[:, i - 1]) + np.maximum(0, eps_dot[:, i])
        velocity[:, i] = velocity[:, i - 1] + 2 * HALF_WIDTH * gamma_dot0 * rate * (x[i - 1] - x[i]) / 2
    velocity = velocity - velocity[:, -1:]

    dt = np.diff(times, prepend=times[0])
    disp = np.zeros_like(velocity)
    for k in range(1, len(times)):
        disp[k] = disp[k - 1] + (HALF_WIDTH ** 2 / DIFFUSIVITY) * ((velocity[k - 1] + velocity[k]) * dt[k] / 2)

    years = (HALF_WIDTH ** 2 / DIFFUSIVITY * times) / SECONDS_PER_YEAR
    return interp1d(years, disp[:, 0] * SCALE_MM, fill_value='extrapolate')


def simulate(t, red, black, params):
    """Model displacement and phi over one segment starting at t[0]."""
    tau, shift_red, shift_black, offset_red, offset_black, slope, phi_init = params
    s = t - t[0]
    phi = 1.0 - (1.0 - phi_init) * np.exp(-s / tau)
    u = (1.0 - phi) * (red(s + shift_red) + offset_red) + phi * (black(s + shift_black) + offset_black)
    return u + (slope * s), phi


def misfit(params, t, u, red, black):
    """Mean squared error plus penalties on the starting jump and on the peak-to-peak amplitude."""
    model, _ = simulate(t, red, black, params)
    mse = np.mean((model - u) ** 2)
    jump = np.abs(model[0] - 0.0)
    amplitude = np.abs(np.ptp(model) - np.ptp(u))
    return mse + (5.0 * amplitude) + (10.0 * jump)
