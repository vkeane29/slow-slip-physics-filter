"""Transitions picked from the GNSS displacement alone (Section 2.3, Text S4)."""
import numpy as np
import pandas as pd

from physics_filter.series import DAYS

FRACTIONS = np.round(np.arange(0.15, 0.61, 0.05), 2)


def smooth(t, u):
    """Daily 31-day running median."""
    day = np.arange(t[0], t[-1], 1 / DAYS)
    daily_u = pd.Series(np.interp(day, t, u))
    return day, daily_u.rolling(31, center=True, min_periods=10).median().bfill().ffill().values


def releases(t, u, frac):
    """(peak, trough) of every drop larger than X = frac (u95 - u5) in the smoothed series."""
    day, y = smooth(t, u)
    X = frac * (np.percentile(y, 95) - np.percentile(y, 5))
    found = []
    k, n = 0, len(y)
    while k < n:
        peak = j = k
        while j < n and y[peak] - y[j] < X:
            if y[j] > y[peak]:
                peak = j
            j += 1
        if j >= n:
            break
        trough = j
        while j < n and y[j] - y[trough] < X / 2:
            if y[j] < y[trough]:
                trough = j
            j += 1
        found.append((day[peak], day[trough]))
        k = trough
    edge = 30 / DAYS
    return [(a, b) for a, b in found if t[0] + edge < a < t[-1] - edge], X


def onset(t, u, start, end):
    """Break point of a two-segment (bent-line) regression between start and end."""
    m = (t >= start) & (t <= end)
    tt, uu = t[m], u[m]
    if len(tt) < 20:
        return None
    best_rss, best_t0 = np.inf, None
    for t0 in np.arange(start + 20 / DAYS, end - 10 / DAYS, 2 / DAYS):
        A = np.column_stack([np.ones_like(tt), np.minimum(tt - t0, 0), np.maximum(tt - t0, 0)])
        rss = np.linalg.lstsq(A, uu, rcond=None)[1]
        if len(rss) and rss[0] < best_rss:
            best_rss, best_t0 = rss[0], t0
    return best_t0


def transitions(t, u, frac=0.20):
    """Transition times (release onsets), release windows (onset, trough) and the threshold X.

    The onset is searched from 120 days before the release peak to the trough. In long releases the bend at the
    bottom of the drop can win, so an onset found after half the drop is searched again up to the half-drop point."""
    drops, X = releases(t, u, frac)
    day, y = smooth(t, u)
    onsets, windows = [], []
    for peak, trough in drops:
        t0 = onset(t, u, peak - 120 / DAYS, max(trough, peak + 60 / DAYS))
        top, bottom = np.interp(peak, day, y), np.interp(trough, day, y)
        during = (day >= peak) & (day <= trough)
        half = day[during][np.argmax(y[during] <= top - 0.5 * (top - bottom))] if during.any() else trough
        if t0 is not None and t0 > half:
            t0 = onset(t, u, peak - 120 / DAYS, max(half, peak + 30 / DAYS))
        if t0 is not None:
            onsets.append(t0)
            windows.append((t0, trough))
    order = np.argsort(onsets)
    return np.array(onsets)[order], [windows[i] for i in order], X


def median_interval(all_series, frac):
    intervals = [np.diff(transitions(s['t'], s['u'], frac)[0]) for s in all_series]
    intervals = np.concatenate(intervals + [np.array([])])
    median = np.median(intervals) if len(intervals) >= 3 else np.nan
    return median, len(intervals)


def plateau(all_series):
    """Smallest fraction where the median interval changes by < 10% at the next step and < 15% two steps on."""
    medians = {f: median_interval(all_series, f) for f in FRACTIONS}
    for i, f in enumerate(FRACTIONS[:-2]):
        m0, m1, m2 = medians[f][0], medians[FRACTIONS[i + 1]][0], medians[FRACTIONS[i + 2]][0]
        if np.isfinite([m0, m1, m2]).all() and abs(m1 / m0 - 1) < 0.10 and abs(m2 / m0 - 1) < 0.15:
            return f, medians
    return None, medians
