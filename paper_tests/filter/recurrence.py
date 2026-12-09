"""Median transition interval against threshold fraction (Table S5, Fig. S1) and agreement with the published recurrence (Table 1).

    python -m paper_tests.filter.recurrence   -> results/paper/thresholds.csv, recurrence.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from physics_filter.series import series, thresholds
from physics_filter.transitions import FRACTIONS, median_interval
from paper_tests.tools import MARGINS, OUT

PUBLISHED = {'cascadia': (14 / 12, 14 / 12), 'nz': (1, 2), 'nz_south': (5, 5), 'bungo': (6, 7),
             'yaeyama': (0.5, 0.5), 'nicoya': (1.5, 2), 'guerrero': (4, 4)}

plateau = thresholds()
curves, comparison = [], []
for region, (name, _) in MARGINS.items():
    all_series = series(region)
    medians = {f: median_interval(all_series, f)[0] for f in FRACTIONS}
    curves.append(dict(margin=name, plateau=plateau.get(region), **{f'{f:.2f}': round(medians[f], 2) for f in FRACTIONS}))
    if region in PUBLISHED and plateau.get(region):
        lo, hi = PUBLISHED[region]
        ours = medians[round(plateau[region], 2)]
        comparison.append(dict(margin=name, ours=round(ours, 2), published_lo=lo, published_hi=hi,
                               within_15pct=lo * 0.85 <= ours <= hi * 1.15))
    print(curves[-1], flush=True)
pd.DataFrame(curves).to_csv(f'{OUT}/thresholds.csv', index=False)

result = pd.DataFrame(comparison)
result.to_csv(f'{OUT}/recurrence.csv', index=False)
middle = (result.published_lo + result.published_hi) / 2
r, p = pearsonr(np.log(result.ours), np.log(middle))
print(result.to_string(index=False))
print(f'within 15%: {result.within_15pct.sum()}/{len(result)}; Pearson r (log) {r:.2f}, p {p:.5f}; '
      f'median difference {100 * np.median(np.abs(result.ours / middle - 1)):.0f}%')
